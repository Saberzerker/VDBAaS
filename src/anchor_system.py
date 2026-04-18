# src/anchor_system.py
"""
Anchor System - Velocity-Based Trajectory Prediction with Query-Count Decay

Core innovations (v2):
1. Kalman velocity vector: v_t = alpha*(a_t - a_{t-1}) + (1-alpha)*v_{t-1}
   Prediction: a_t + v_t * Delta_t
   Based on: Kalman filter for trajectory prediction, Kalman 1960.
   Applied to semantic space: anchor "velocity" captures drift in query intent.

2. Query-count exponential decay: strength *= lambda^Delta_q
   Replaces wall-clock idle decay with query-count-based decay.
   Ensures decay is session-proportional, not clock-proportional.

3. Advection-based cache reshaping: prediction = a_t + v_t * Delta_t
   Cache "flows" toward predicted query regions, analogous to
   partial differential equation advection: d_phi/dt + v . grad(phi) = 0

Author: Saberzerker (v2: Kalman velocity + query-count decay + advection)
Date: 2026-04-18
"""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    ANCHOR_WEAK_THRESHOLD,
    ANCHOR_MEDIUM_THRESHOLD,
    ANCHOR_STRONG_THRESHOLD,
    ANCHOR_PERMANENT_THRESHOLD,
    PREDICTION_SIMILARITY_THRESHOLD,
    PREFETCH_K,
    VECTOR_DIMENSION,
)

logger = logging.getLogger(__name__)
PREDICTION_HORIZON_QUERIES = 3
MIN_ANCHOR_ATTEMPTS = 20
MEDIUM_ANCHOR_HIT_RATE = 0.10
STRONG_ANCHOR_HIT_RATE = 0.25
PERMANENT_ANCHOR_MIN_ATTEMPTS = 50
PERMANENT_ANCHOR_HIT_RATE = 0.40

# Per Kalman velocity vector
VELOCITY_ALPHA = 0.4  # EMA smoothing for velocity update
VELOCITY_MIN_NORM = 1e-6  # Below this, velocity is treated as zero

# Per query-count exponential decay
# lambda^Delta_q: lambda=0.95 means 5% decay per query gap
# After 14 queries idle: 0.95^14 = 0.49 (halved)
# After 45 queries idle: 0.95^45 = 0.10 (near-dead)
DECAY_LAMBDA_WEAK = 0.95
DECAY_LAMBDA_MEDIUM = 0.98
DECAY_LAMBDA_STRONG = 0.995
DECAY_LAMBDA_PERMANENT = 1.0  # Permanent anchors never decay
DECAY_STRENGTH_FLOOR = 0.1  # Remove anchors below this


class AnchorType(Enum):
    WEAK = "weak"
    MEDIUM = "medium"
    STRONG = "strong"
    PERMANENT = "permanent"


@dataclass
class Anchor:
    """
    An anchor is a "pin" in semantic space with Kalman velocity.

    Tracks:
    - Where user went AFTER this query (children)
    - How often predictions were correct (hits/misses)
    - Velocity vector: Kalman-style EMA of positional deltas
    - Query-count-based decay: strength *= lambda^Delta_q
    """

    id: int
    vector: np.ndarray
    query_id: str
    query_text: str
    strength: float
    anchor_type: AnchorType
    created_at: float
    last_accessed: float
    hits: int
    misses: int
    parent_id: Optional[int]
    children_ids: List[int]
    predictions: List[np.ndarray]
    metadata: Dict

    # Per Kalman velocity vector / trajectory prediction
    velocity: Optional[np.ndarray] = None
    prev_vector: Optional[np.ndarray] = None
    # Per query-count exponential decay
    last_access_query_num: int = 0


@dataclass
class PendingPrediction:
    """Tracks a prediction until it matches or expires."""

    id: int
    vector: np.ndarray
    anchor_id: int
    created_query_num: int
    expiry_query_num: int


class AnchorSystem:
    """
    Manages anchor graph with Kalman velocity and query-count decay.

    Key operations:
    1. create_anchor() - Add new pin, update parent velocity
    2. generate_predictions() - Velocity-based (advection) prediction
    3. check_prediction_match() - Did we predict correctly?
    4. strengthen_anchor() - Reward correct predictions
    5. decay_anchors_by_query_count() - Query-count exponential decay
    """

    def __init__(self):
        self.anchors: Dict[int, Anchor] = {}
        self.anchor_counter = 0
        self.active_predictions: Dict[int, PendingPrediction] = {}
        self.prediction_counter = 0
        self.global_query_count = 0

        logger.info(
            "[ANCHORS] Initialized anchor system (v2: Kalman velocity + query-count decay)"
        )

    # ═══════════════════════════════════════════════════════════
    # ANCHOR CREATION
    # ═══════════════════════════════════════════════════════════

    def create_anchor(
        self,
        query_vector: np.ndarray,
        query_id: str,
        query_text: str = "",
        parent_anchor_id: Optional[int] = None,
        query_num: int = 0,
    ) -> int:
        """
        Create new anchor and update parent velocity.

        Per Kalman velocity: when a child anchor is created under a parent,
        the parent's velocity is updated: v_parent = alpha*(child - parent) + (1-alpha)*v_parent.
        This captures the drift from parent to child in semantic space.
        """
        anchor_id = self.anchor_counter
        self.anchor_counter += 1

        anchor = Anchor(
            id=anchor_id,
            vector=query_vector.copy(),
            query_id=query_id,
            query_text=query_text,
            strength=0.0 if parent_anchor_id is None else 1.0,
            anchor_type=AnchorType.WEAK,
            created_at=time.time(),
            last_accessed=time.time(),
            hits=0,
            misses=0,
            parent_id=parent_anchor_id,
            children_ids=[],
            predictions=[],
            metadata={},
            velocity=None,
            prev_vector=None,
            last_access_query_num=query_num,
        )

        self.anchors[anchor_id] = anchor

        # Per Kalman velocity vector: update parent velocity when child is created
        if parent_anchor_id is not None and parent_anchor_id in self.anchors:
            parent = self.anchors[parent_anchor_id]
            parent.children_ids.append(anchor_id)
            self._update_velocity(parent, query_vector)
            logger.debug(
                f"[ANCHORS] Created Anchor #{anchor_id} (child of #{parent_anchor_id}), "
                f"parent velocity updated"
            )
        else:
            logger.debug(f"[ANCHORS] Created Anchor #{anchor_id} (root)")

        return anchor_id

    def _update_velocity(self, anchor: Anchor, new_position: np.ndarray) -> None:
        """
        Update anchor velocity using Kalman-style EMA.

        Per Kalman velocity vector:
          v_t = alpha * (a_new - a_current) + (1 - alpha) * v_{t-1}

        The positional delta (a_new - a_current) is the instantaneous velocity
        observation. The EMA smooths it like a Kalman filter's prediction step.
        """
        delta = new_position - anchor.vector

        if anchor.velocity is None:
            anchor.velocity = VELOCITY_ALPHA * delta
        else:
            anchor.velocity = (
                VELOCITY_ALPHA * delta + (1 - VELOCITY_ALPHA) * anchor.velocity
            )

        # Store previous position for future velocity updates
        anchor.prev_vector = anchor.vector.copy()

    # ═══════════════════════════════════════════════════════════
    # PREDICTION GENERATION (VELOCITY-BASED / ADVECTION)
    # ═══════════════════════════════════════════════════════════

    def generate_predictions(
        self,
        anchor_id: int,
        centroid: Optional[np.ndarray] = None,
        count: int = PREFETCH_K,
        noise_scale: float = 0.15,
        query_num: int = 0,
    ) -> List[np.ndarray]:
        """
        Generate velocity-based (advection) trajectory predictions.

        Per advection analogy: cache "flows" toward predicted query regions.
          prediction = a_t + v_t * Delta_t

        If anchor has no velocity yet, falls back to centroid-guided
        momentum (backward-compatible).
        """
        if anchor_id not in self.anchors:
            logger.warning(f"[ANCHORS] Anchor #{anchor_id} not found")
            return []

        anchor = self.anchors[anchor_id]
        anchor_vec = anchor.vector

        predictions = []

        # Per Kalman velocity: use velocity if available
        has_velocity = (
            anchor.velocity is not None
            and np.linalg.norm(anchor.velocity) > VELOCITY_MIN_NORM
        )

        if has_velocity:
            # VELOCITY-BASED (ADVECTION) PREDICTION
            # prediction = a_t + v_t * Delta_t
            # Delta_t varies per prediction to spread them along the trajectory
            vel_norm = np.linalg.norm(anchor.velocity)
            vel_dir = anchor.velocity / vel_norm

            for i in range(count):
                delta_t = (i + 1) / (count + 1)  # 0.16, 0.33, 0.5, 0.66, 0.83

                # Scale velocity magnitude by delta_t
                pred = anchor_vec + vel_dir * vel_norm * delta_t

                # Add controlled noise for exploration
                noise = np.random.normal(0, noise_scale * 0.5, pred.shape)
                pred = pred + noise

                # Normalize to unit sphere
                norm = np.linalg.norm(pred)
                if norm > 0:
                    pred = pred / norm

                predictions.append(pred)

            logger.debug(
                f"[PREDICTIONS] Generated {count} velocity predictions "
                f"(vel_norm={vel_norm:.4f})"
            )

        elif centroid is not None:
            # FALLBACK: Centroid-guided momentum (legacy)
            total_predictions = anchor.hits + anchor.misses
            success_rate = anchor.hits / max(total_predictions, 1)
            momentum = 0.5 + (0.4 * success_rate)

            for i in range(count):
                pred = momentum * centroid + (1 - momentum) * anchor_vec
                noise = np.random.normal(0, noise_scale, pred.shape)
                pred = pred + noise
                norm = np.linalg.norm(pred)
                if norm > 0:
                    pred = pred / norm
                predictions.append(pred)

            logger.debug(
                f"[PREDICTIONS] Generated {count} centroid predictions (momentum={momentum:.2f})"
            )

        else:
            # RANDOM WALK (no velocity, no centroid)
            for i in range(count):
                noise = np.random.normal(0, noise_scale * 2, anchor_vec.shape)
                pred = anchor_vec + noise
                norm = np.linalg.norm(pred)
                if norm > 0:
                    pred = pred / norm
                predictions.append(pred)

            logger.debug(f"[PREDICTIONS] Generated {count} random walk predictions")

        anchor.predictions = predictions
        return predictions

    def generate_trajectory_prediction(
        self, query_vector: np.ndarray, target_vector: np.ndarray, momentum: float = 0.9
    ) -> np.ndarray:
        """Generate single prediction along trajectory (legacy interface)."""
        pred = momentum * target_vector + (1 - momentum) * query_vector
        norm = np.linalg.norm(pred)
        if norm > 0:
            pred = pred / norm
        return pred

    def register_prediction(
        self,
        prediction_vector: np.ndarray,
        anchor_id: int,
        created_query_num: int,
        horizon_queries: int = PREDICTION_HORIZON_QUERIES,
    ):
        """Register prediction for future matching."""
        pred_id = self.prediction_counter
        self.prediction_counter += 1

        self.active_predictions[pred_id] = PendingPrediction(
            id=pred_id,
            vector=prediction_vector.copy(),
            anchor_id=anchor_id,
            created_query_num=created_query_num,
            expiry_query_num=created_query_num + horizon_queries,
        )

        logger.debug(
            f"[PREDICTIONS] Registered prediction #{pred_id} from Anchor #{anchor_id}"
        )

    # ═══════════════════════════════════════════════════════════
    # PREDICTION MATCHING
    # ═══════════════════════════════════════════════════════════

    def check_prediction_match(
        self,
        query_vector: np.ndarray,
        query_id: str,
        query_number: Optional[int] = None,
    ) -> Optional[Tuple[int, int, float]]:
        """Check if query matches any active predictions."""
        if not self.active_predictions:
            return None

        best_match = None
        best_similarity = 0.0
        best_pred_id = None
        best_anchor_id = None

        for pred_id, pending in self.active_predictions.items():
            if query_number is not None and pending.expiry_query_num < query_number:
                continue

            similarity = self._cosine_similarity(query_vector, pending.vector)

            if similarity > best_similarity:
                best_similarity = similarity
                best_pred_id = pred_id
                best_anchor_id = pending.anchor_id
                best_match = pred_id

        if best_similarity >= PREDICTION_SIMILARITY_THRESHOLD:
            logger.info(
                f"[MATCH] Query matched prediction #{best_pred_id} "
                f"from Anchor #{best_anchor_id} (sim={best_similarity:.3f})"
            )
            del self.active_predictions[best_pred_id]
            return best_pred_id, best_anchor_id, best_similarity

        return None

    def expire_predictions(self, current_query_num: int) -> List[int]:
        """Expire stale predictions and assign at most one miss per source anchor."""
        expired_ids = [
            pred_id
            for pred_id, pending in self.active_predictions.items()
            if pending.expiry_query_num <= current_query_num
        ]
        if not expired_ids:
            return []

        expired_anchor_ids = []
        seen_anchor_ids = set()
        for pred_id in expired_ids:
            pending = self.active_predictions.pop(pred_id, None)
            if pending is None:
                continue
            if pending.anchor_id in seen_anchor_ids:
                continue
            seen_anchor_ids.add(pending.anchor_id)
            expired_anchor_ids.append(pending.anchor_id)

        for anchor_id in expired_anchor_ids:
            self.weaken_anchor(anchor_id, penalty=0.5)

        if expired_anchor_ids:
            logger.debug(
                f"[PREDICTIONS] Expired predictions for {len(expired_anchor_ids)} anchor(s)"
            )

        return expired_anchor_ids

    # ═══════════════════════════════════════════════════════════
    # REINFORCEMENT (STRENGTHEN/WEAKEN)
    # ═══════════════════════════════════════════════════════════

    def strengthen_anchor(self, anchor_id: int, reward: float = 1.0):
        """Strengthen anchor after correct prediction."""
        if anchor_id not in self.anchors:
            return

        anchor = self.anchors[anchor_id]

        old_strength = anchor.strength
        anchor.strength += reward
        anchor.hits += 1
        anchor.last_accessed = time.time()

        old_type = anchor.anchor_type
        anchor.anchor_type = self._determine_anchor_type(anchor)

        # Propagate to parent
        if anchor.parent_id is not None and anchor.parent_id in self.anchors:
            parent = self.anchors[anchor.parent_id]
            parent.strength += reward * 0.5
            parent.anchor_type = self._determine_anchor_type(parent)

        logger.info(
            f"[REINFORCE] Anchor #{anchor_id}: "
            f"{old_strength:.1f} -> {anchor.strength:.1f} "
            f"({old_type.value} -> {anchor.anchor_type.value})"
        )

    def weaken_anchor(self, anchor_id: int, penalty: float = 0.5):
        """Weaken anchor after incorrect prediction."""
        if anchor_id not in self.anchors:
            return

        anchor = self.anchors[anchor_id]

        old_strength = anchor.strength
        anchor.strength = max(0.0, anchor.strength - penalty)
        anchor.misses += 1

        old_type = anchor.anchor_type
        anchor.anchor_type = self._determine_anchor_type(anchor)

        logger.debug(
            f"[WEAKEN] Anchor #{anchor_id}: "
            f"{old_strength:.1f} -> {anchor.strength:.1f} "
            f"({old_type.value} -> {anchor.anchor_type.value})"
        )

    def _determine_anchor_type(self, anchor: Anchor) -> AnchorType:
        """Determine anchor type from attempts and hit-rate."""
        attempts = anchor.hits + anchor.misses
        hit_rate = (anchor.hits / attempts) if attempts > 0 else 0.0

        if (
            attempts >= PERMANENT_ANCHOR_MIN_ATTEMPTS
            and hit_rate >= PERMANENT_ANCHOR_HIT_RATE
        ):
            return AnchorType.PERMANENT
        if attempts >= MIN_ANCHOR_ATTEMPTS and hit_rate > STRONG_ANCHOR_HIT_RATE:
            return AnchorType.STRONG
        if attempts >= MIN_ANCHOR_ATTEMPTS and hit_rate >= MEDIUM_ANCHOR_HIT_RATE:
            return AnchorType.MEDIUM
        return AnchorType.WEAK

    # ═══════════════════════════════════════════════════════════
    # DECAY & EVICTION (QUERY-COUNT EXPONENTIAL DECAY)
    # ═══════════════════════════════════════════════════════════

    def decay_anchors_by_query_count(self, current_query_num: int) -> int:
        """
        Decay anchors using query-count exponential decay.

        Per query-count exponential decay:
          strength *= lambda^Delta_q
        where Delta_q = current_query_num - anchor.last_access_query_num

        This replaces wall-clock idle decay. Advantages:
        - Session-proportional: decay rate matches query cadence
        - No clock dependency: works correctly across sleep/wake cycles
        - Deterministic: same number of queries = same decay, regardless of time

        Lambda values per type:
        - WEAK:      0.95  (5% per query gap, halved after 14 queries)
        - MEDIUM:    0.98  (2% per query gap)
        - STRONG:    0.995 (0.5% per query gap)
        - PERMANENT: 1.0   (no decay)
        """
        to_remove = []

        for anchor_id, anchor in self.anchors.items():
            delta_q = current_query_num - anchor.last_access_query_num
            if delta_q <= 0:
                continue

            # Select lambda per anchor type
            if anchor.anchor_type == AnchorType.PERMANENT:
                continue  # No decay
            elif anchor.anchor_type == AnchorType.STRONG:
                lam = DECAY_LAMBDA_STRONG
            elif anchor.anchor_type == AnchorType.MEDIUM:
                lam = DECAY_LAMBDA_MEDIUM
            else:
                lam = DECAY_LAMBDA_WEAK

            # Per query-count exponential decay: strength *= lambda^Delta_q
            decay_factor = lam**delta_q
            anchor.strength *= decay_factor

            # Update access query num so we don't re-decay the same gap
            anchor.last_access_query_num = current_query_num

            if anchor.strength < DECAY_STRENGTH_FLOOR:
                to_remove.append(anchor_id)

        for anchor_id in to_remove:
            del self.anchors[anchor_id]
            logger.debug(
                f"[DECAY] Removed Anchor #{anchor_id} (strength < {DECAY_STRENGTH_FLOOR})"
            )

        if to_remove:
            logger.info(
                f"[DECAY] Removed {len(to_remove)} decayed anchors (query-count decay)"
            )

        return len(to_remove)

    def decay_weak_anchors(self, decay_rate: float = 0.1):
        """
        Legacy wall-clock decay. Now delegates to query-count decay
        using the global query counter.
        """
        self.decay_anchors_by_query_count(self.global_query_count)

    # ═══════════════════════════════════════════════════════════
    # QUERIES
    # ═══════════════════════════════════════════════════════════

    def get_strong_anchors(self) -> List[Anchor]:
        """Get all STRONG or PERMANENT anchors."""
        return [
            anchor
            for anchor in self.anchors.values()
            if anchor.anchor_type in [AnchorType.STRONG, AnchorType.PERMANENT]
        ]

    def get_anchor_by_id(self, anchor_id: int) -> Optional[Anchor]:
        """Get specific anchor by ID."""
        return self.anchors.get(anchor_id)

    def get_anchor_stats(self) -> Dict:
        """Get comprehensive anchor statistics."""
        if not self.anchors:
            return {
                "total_anchors": 0,
                "active_predictions": 0,
                "anchor_types": {},
                "avg_strength": 0.0,
                "prediction_accuracy": 0.0,
                "anchors_with_velocity": 0,
            }

        type_counts = {"weak": 0, "medium": 0, "strong": 0, "permanent": 0}
        total_hits = 0
        total_predictions = 0
        total_strength = 0.0
        anchors_with_velocity = 0

        for anchor in self.anchors.values():
            type_counts[anchor.anchor_type.value] += 1
            total_hits += anchor.hits
            total_predictions += anchor.hits + anchor.misses
            total_strength += anchor.strength
            if (
                anchor.velocity is not None
                and np.linalg.norm(anchor.velocity) > VELOCITY_MIN_NORM
            ):
                anchors_with_velocity += 1

        prediction_accuracy = (
            total_hits / total_predictions * 100 if total_predictions > 0 else 0.0
        )

        return {
            "total_anchors": len(self.anchors),
            "active_predictions": len(self.active_predictions),
            "anchor_types": type_counts,
            "avg_strength": total_strength / len(self.anchors),
            "max_strength": max(a.strength for a in self.anchors.values()),
            "prediction_accuracy": prediction_accuracy,
            "prediction_attempts": total_predictions,
            "total_hits": total_hits,
            "total_misses": total_predictions - total_hits,
            "anchors_with_velocity": anchors_with_velocity,
        }

    def get_anchor_graph(self) -> Dict:
        """Get anchor graph structure for visualization."""
        nodes = []
        edges = []

        for anchor in self.anchors.values():
            vel_norm = 0.0
            if anchor.velocity is not None:
                vel_norm = float(np.linalg.norm(anchor.velocity))
            nodes.append(
                {
                    "id": anchor.id,
                    "label": anchor.query_text[:30],
                    "type": anchor.anchor_type.value,
                    "strength": anchor.strength,
                    "hits": anchor.hits,
                    "misses": anchor.misses,
                    "velocity_norm": vel_norm,
                }
            )

            for child_id in anchor.children_ids:
                edges.append(
                    {"from": anchor.id, "to": child_id, "weight": anchor.strength}
                )

        return {"nodes": nodes, "edges": edges}

    # ═══════════════════════════════════════════════════════════
    # UTILITIES
    # ═══════════════════════════════════════════════════════════

    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot = np.dot(v1, v2)
        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
        return dot / norm if norm > 0 else 0.0
