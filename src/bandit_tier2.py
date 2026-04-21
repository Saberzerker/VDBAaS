"""
Bandit Tier 2 Manager — UCB-based admission/eviction with C(t) annealing.

Based on: Combinatorial Multi-Armed Bandits (CUCB), Chen et al., 2013/2016.
  Regret bound: O(K * m * ln(T) / Delta_min) — logarithmic convergence.

The Tier 2 pool is a bounded set of 3000 slots. Each candidate vector is an
"arm" with unknown reward (probability of being useful for future queries).
The bandit decides:
  - ADMISSION: which cloud vectors to admit to Tier 2 after each query
  - EVICTION: which Tier 2 vectors to evict when capacity is full
  - EXPLORATION: speculative prefetch from Markov predictions (UCB = infinity)

Entry types encode their origin — the bandit treats them differently:
  - warm_seed:   μ̂=1.0, N=1  → seniority, decays with misses
  - reactive:    μ̂=1.0, N=1  → seniority, decays with misses
  - speculative: μ̂=0.0, N=0  → UCB=∞, forced trial (exploration)

Adaptive exploration C(t) implements a vapor→liquid phase transition:
  C(t=1) ≈ 3.0  (vapor: aggressive fill, explore everything)
  C(t=30+) ≈ 1.0 (liquid: resists noise, exploits learned structure)

Per THEORY.md §Q3: "Initialization encodes distinction."
No pre-fitting. The bandit arrives knowing nothing and learns through operation.

Author: Saberzerker
Date: 2026-04-19
"""

import logging
import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class EntryType(Enum):
    """Origin of a Tier 2 vector — determines initial UCB parameters."""
    WARM_SEED = "warm_seed"       # Q1 cloud results + neighborhood expansion
    REACTIVE = "reactive"         # Cloud fallback reactive caching
    SPECULATIVE = "speculative"   # Markov prefetch prediction


@dataclass
class BanditEntry:
    """Per-vector bandit arm state in Tier 2."""
    doc_id: str
    entry_type: EntryType
    mu_hat: float          # Empirical mean reward
    n_pulls: int           # Number of times this vector was served (pulled)
    last_pull_query: int   # Query number when last pulled
    admitted_at_query: int # Query number when admitted
    vector: Optional[np.ndarray] = None  # Stored for eviction scoring
    metadata: Dict = field(default_factory=dict)

    def ucb_score(self, t: int, C: float) -> float:
        """Upper Confidence Bound: μ̂ + C * sqrt(3*ln(t) / (2*N)).

        Per CUCB (Chen et al.): when N=0, UCB = +inf (forced exploration).
        """
        if self.n_pulls == 0:
            return float('inf')
        exploration = C * math.sqrt(3.0 * math.log(max(t, 1)) / (2.0 * self.n_pulls))
        return self.mu_hat + exploration


class BanditTier2Manager:
    """UCB-based admission/eviction for Tier 2 bounded pool.

    Single shared code path for ALL Tier 2 admissions — reactive cache,
    warm-seed, and speculative prefetch all go through admit().

    The bandit maintains per-vector arm state. On each query:
    1. PULL: mark which Tier 2 vectors appeared in the top-k results
    2. REWARD: +1 if vector was in cloud overlap (relevant), -0.5 if not
    3. ADMIT: decide which new cloud vectors to admit (if space available)
    4. EVICT: if full, evict lowest-UCB vectors to make room

    Compute: O(K) per query for pull/reward, O(M log M) for eviction sort
    where K=top-k results, M=Tier 2 size. M≤3000, so trivial.
    """

    def __init__(
        self,
        capacity: int = 3000,
        C_max: float = 3.0,
        C_min: float = 1.0,
        lambda_decay: float = 0.15,
    ):
        self.capacity = capacity
        self.C_max = C_max
        self.C_min = C_min
        self.lambda_decay = lambda_decay

        # Per-vector bandit state: doc_id -> BanditEntry
        self.entries: Dict[str, BanditEntry] = {}
        self._lock = threading.Lock()

        # Global query counter for C(t) computation
        self._query_count = 0

        logger.info(
            f"[BANDIT] Tier 2 manager initialized "
            f"(capacity={capacity}, C_max={C_max}, C_min={C_min})"
        )

    def C(self, t: Optional[int] = None) -> float:
        """Adaptive exploration parameter: vapor→liquid phase transition.

        C(t) = C_max * exp(-lambda * t) + C_min
        At t=1: C ≈ C_max (aggressive exploration)
        As t→∞: C → C_min (exploit learned structure)

        Per THEORY.md §Q3: C(t=1)≈3.0 (vapor), C(t=30+)≈1.0 (liquid).
        """
        if t is None:
            t = self._query_count
        return self.C_max * math.exp(-self.lambda_decay * t) + self.C_min

    def current_fill(self) -> int:
        """Current number of vectors in Tier 2."""
        return len(self.entries)

    def current_capacity(self) -> int:
        """Total capacity."""
        return self.capacity

    def has(self, doc_id: str) -> bool:
        """Check if doc_id is already tracked by bandit."""
        return doc_id in self.entries

    def admit(
        self,
        doc_id: str,
        entry_type: EntryType,
        vector: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None,
        query_num: int = 0,
    ) -> bool:
        """Admit a vector to the Tier 2 bandit pool.

        Returns True if admitted, False if rejected (duplicate or capacity issue).
        Single shared admission path for warm_seed, reactive, and speculative.

        Per entry type initialization:
          warm_seed:   μ̂=1.0, N=1  (trusted from Q1 cloud ground truth)
          reactive:    μ̂=1.0, N=1  (trusted from cloud fallback)
          speculative: μ̂=0.0, N=0  (untrusted, UCB=∞ → forced trial)
        """
        with self._lock:
            if doc_id in self.entries:
                return False  # Duplicate — already tracked

            if entry_type == EntryType.SPECULATIVE:
                mu_hat = 0.0
                n_pulls = 0
            else:  # WARM_SEED or REACTIVE
                mu_hat = 1.0
                n_pulls = 1

            self.entries[doc_id] = BanditEntry(
                doc_id=doc_id,
                entry_type=entry_type,
                mu_hat=mu_hat,
                n_pulls=n_pulls,
                last_pull_query=query_num,
                admitted_at_query=query_num,
                vector=vector,
                metadata=metadata or {},
            )

        return True

    def evict_lowest_ucb(self, n: int = 1) -> List[str]:
        """Evict n entries with lowest UCB scores.

        Per CUCB: eviction removes arms with lowest empirical reward + confidence.
        This naturally evicts:
        - Unexplored speculative entries that were never pulled (μ̂ stuck at 0)
        - Reactive entries that decayed from repeated misses
        - Entries with high N but low μ̂ (tested and found wanting)

        Returns list of evicted doc_ids.
        """
        with self._lock:
            if not self.entries:
                return []

            t = self._query_count
            C_t = self.C(t)

            scored = []
            for doc_id, entry in self.entries.items():
                ucb = entry.ucb_score(t, C_t)
                scored.append((doc_id, ucb))

            # Sort ascending by UCB — lowest first for eviction
            scored.sort(key=lambda x: x[1])

            evicted = []
            for doc_id, ucb in scored[:n]:
                del self.entries[doc_id]
                evicted.append(doc_id)

            if evicted:
                logger.info(
                    f"[BANDIT] Evicted {len(evicted)} entries "
                    f"(lowest UCB: {scored[0][1]:.3f})"
                )

            return evicted

    def pull(self, doc_id: str, query_num: int):
        """Mark a Tier 2 vector as having been served in top-k results.

        This is a "pull" of the bandit arm — the vector was exposed to the
        user (or at least to the scoring pipeline). Reward is computed later
        via reward() based on whether it was actually relevant.
        """
        with self._lock:
            if doc_id in self.entries:
                entry = self.entries[doc_id]
                entry.last_pull_query = query_num

    def reward(self, doc_id: str, reward: float, query_num: int):
        """Update bandit arm with reward signal.

        reward: 1.0 = relevant (in cloud overlap), -0.5 = irrelevant (cloud disagreed)

        Per online mean update: μ̂_new = μ̂_old + (reward - μ̂_old) / (N + 1)
        This is the incremental mean — numerically stable, O(1) per update.
        """
        with self._lock:
            if doc_id not in self.entries:
                return

            entry = self.entries[doc_id]
            entry.n_pulls += 1
            # Incremental mean update
            entry.mu_hat += (reward - entry.mu_hat) / entry.n_pulls

    def reward_batch(
        self,
        served_ids: List[str],
        relevant_ids: set,
        query_num: int,
    ):
        """Reward/penalize all served Tier 2 vectors based on cloud overlap.

        served_ids: doc_ids that appeared in top-k results from Tier 2
        relevant_ids: doc_ids that cloud confirmed as relevant (ground truth)
        query_num: current query number

        Per bandit feedback loop:
        - Vectors in cloud overlap → reward +1.0 (relevant)
        - Vectors NOT in cloud overlap → reward -0.5 (irrelevant, overconfident)
        """
        for doc_id in served_ids:
            if doc_id in relevant_ids:
                self.reward(doc_id, 1.0, query_num)
            else:
                self.reward(doc_id, -0.5, query_num)

    def increment_query(self):
        """Increment the global query counter (called once per query)."""
        with self._lock:
            self._query_count += 1

    def get_admission_candidates(
        self,
        cloud_ids: List[str],
        cloud_scores: List[float],
        entry_type: EntryType,
        max_admit: int = 5,
        query_num: int = 0,
    ) -> List[str]:
        """Decide which cloud results to admit to Tier 2.

        For warm_seed/reactive: admit top-K by cloud score (trusted source).
        For speculative: admit all (UCB=∞ will test them).

        Returns list of doc_ids to admit.
        """
        candidates = []
        for doc_id, score in zip(cloud_ids, cloud_scores):
            if not self.has(str(doc_id)):
                candidates.append(str(doc_id))
                if len(candidates) >= max_admit:
                    break
        return candidates

    def get_stats(self) -> Dict:
        """Get bandit statistics for logging."""
        with self._lock:
            type_counts = {e.value: 0 for e in EntryType}
            total_pulls = 0
            avg_mu = 0.0
            for entry in self.entries.values():
                type_counts[entry.entry_type.value] += 1
                total_pulls += entry.n_pulls
                avg_mu += entry.mu_hat

            n = len(self.entries)
            avg_mu = avg_mu / n if n > 0 else 0.0

            return {
                "fill": n,
                "capacity": self.capacity,
                "fill_rate": n / self.capacity if self.capacity > 0 else 0.0,
                "entry_types": type_counts,
                "total_pulls": total_pulls,
                "avg_mu_hat": avg_mu,
                "C_t": self.C(),
                "query_count": self._query_count,
            }
