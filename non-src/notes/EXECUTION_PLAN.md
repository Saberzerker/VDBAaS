# VDBaaS — Execution Plan

> Companion to THEORY.md. Concrete tasks, file targets, acceptance criteria.

---

## PHASE 1: PLATT SCALING (Day 1-2)

### Task 1.1: Pre-fit Platt Calibration on TREC-COVID Qrels

**File:** `scripts/fit_platt_calibration.py` (NEW)

**What it does:**
1. Load TREC-COVID qrels from HuggingFace (`BeIR/trec-covid-qrels`, split='test')
2. For each (query_id, corpus_id) pair with score >= 1: load query text from session_manifest, load doc text from corpus.jsonl
3. Compute MiniLM raw cross-encoder score for each pair
4. Fit logistic regression: `P(relevant | raw_score) = sigmoid(a * raw_score + b)`
5. Save (a, b) to `config/platt_calibration.json`
6. Print calibration curve: raw_score vs P(relevant) for verification

**Acceptance:**
- (a, b) values saved
- Calibration curve shows raw 0.999 → calibrated < 0.5 for known-irrelevant pairs
- Script runs in < 5 minutes

**Dependencies:** `cross-encoder/ms-marco-MiniLM-L6-v2` (already loaded), `datasets` package, `scikit-learn`

### Task 1.2: Integrate Platt into Reranker

**File:** `src/reranker.py` (MODIFY)

**What it does:**
1. Load (a, b) from `config/platt_calibration.json` at init
2. In `rerank_with_threshold`: apply `sigmoid(a * raw_score + b)` to convert raw scores to P(relevant)
3. Threshold now means "P(relevant) >= T" where T is a probability, not an arbitrary score
4. Default T = 0.5 (meaningful — "at least 50% chance this is relevant")

**Acceptance:**
- `rerank_with_threshold(query, docs, ids, threshold=0.5)` returns calibrated scores
- Raw 0.9996 → calibrated ~0.1-0.3 for irrelevant pairs
- Raw 0.85 → calibrated ~0.6-0.8 for relevant pairs

### Task 1.3: Add Score Gap Heuristic

**File:** `src/hybrid_router.py` (MODIFY in `_search_parallel_hybrid`)

**What it does:**
```python
# After reranker returns calibrated scores
if best_local_relevance >= self.RERANKER_THRESHOLD:
    # Score gap check: is the system actually discriminating?
    if reranked_local and len(reranked_local) >= 2:
        second_best = reranked_local[1].get('score', 0.0)
        if best_local_relevance - second_best < 0.15:
            logger.info("[GATE] Score gap too small, falling back to cloud")
            best_local_relevance = -10.0  # Force cloud
```

**Acceptance:** Queries where top-2 scores cluster get routed to cloud

### Task 1.4: Run Benchmark + Record Ablation Row 1

**Command:**
```powershell
Remove-Item "data\workloads\beir\trec-covid\dynamic\*" -Force
$env:PYTHONIOENCODING="utf-8"
python -m benchmark.benchmark --variant parallel_hybrid --manifest benchmark/workloads/beir/trec-covid/session_manifest.jsonl --collection hybrid_vdb_beir_trec_covid --top-k 10
```

**Acceptance:**
- nDCG@10 > 0.436 (current baseline)
- Target: 0.55-0.65
- Record to ablation table

---

## PHASE 2: CENTROID+RADIUS ANCHORS + WARM-SEED (Day 3-7)

### Task 2.1: Compute Epsilon from Tier 1 Density

**File:** `scripts/compute_epsilon.py` (NEW)

**What it does:**
1. Load Tier 1 FAISS index
2. For each vector, search top-5 nearest Tier 1 neighbors
3. Compute average distance to 5 nearest neighbors
4. Return 75th percentile of these average distances
5. Save to `config/anchor_epsilon.json`

**Acceptance:** Produces a single float value, e.g., 0.15-0.30

### Task 2.2: Restructure Anchor Dataclass

**File:** `src/anchor_system.py` (MODIFY)

**Changes:**
```python
@dataclass
class Anchor:
    id: int
    centroid: np.ndarray          # Was: query_vector (single point)
    radius: float = 0.0           # NEW: semantic basin boundary
    n: int = 1                    # NEW: number of queries absorbed
    query_id: str = ""
    query_text: str = ""
    strength: float = 1.0
    anchor_type: AnchorType = AnchorType.WEAK
    velocity: np.ndarray = None   # Keep for now, remove in Phase 3
    last_access_query_num: int = 0
    parent_id: Optional[int] = None
    created_query_num: int = 0
    last_accessed: float = 0.0
    hits: int = 0
```

**Key changes to methods:**
- `create_anchor()`: Initialize centroid = query_vector, radius = 0, n = 1
- `update_anchor()`: Online centroid update + radius expansion
- `belongs_to()`: Check if query falls within anchor's basin
- Remove: `generate_predictions()` (velocity-based) — replaced in Phase 3

**Acceptance:** Anchors grow radius as they absorb queries. Membership test works.

### Task 2.3: Implement Warm-Seed from Q1 Cloud Results

**File:** `src/hybrid_router.py` (MODIFY in `_search_parallel_hybrid`)

**What it does:**
1. On first query (query_count == 1): always query cloud
2. Take cloud top-K results (K=10)
3. For each cloud result, fetch its nearest neighbors from cloud (expansion factor = 3)
4. Admit all to Tier 2 with bandit init: (μ̂=0.5, N=1, type="warm_seed")
5. Create first anchor from Q1

**Acceptance:** After Q1, Tier 2 has ~30-50 vectors from cloud neighborhood.

### Task 2.4: Implement Bandit Tier 2 Manager

**File:** `src/bandit_tier2.py` (NEW)

**What it does:**
1. Track per-vector: (μ̂, N, entry_type)
2. `UCB(mu_hat, N, t)` with `C(t) = C_max * exp(-lambda*t) + C_min`
3. `admit(vector, doc_id, entry_type)`: Add to Tier 2 with appropriate init
4. `evict_one()`: Remove lowest-UCB vector when capacity full
5. `record_hit(doc_id)`: Update μ̂ and N for hit vector
6. `get_prediction_candidates(k)`: Return top-k highest-UCB vectors for prefetch targets

**Acceptance:** Bandit manages Tier 2 admission/eviction. C(t) anneals from vapor to liquid.

### Task 2.5: Epsilon Tuning Day

**What:** Run benchmark with epsilon from Task 2.1. If anchors fragment (too many tiny anchors), increase epsilon. If anchors collapse (1-2 mega-anchors), decrease epsilon. Iterate.

**Acceptance:** Anchors form meaningful clusters. 5-15 anchors after 50 queries.

---

## PHASE 3: MARKOV TRANSITIONS (Day 8-14)

### Task 3.1: Implement Markov Transition Matrix

**File:** `src/markov_transitions.py` (NEW)

**What it does:**
1. `MarkovTransitionMatrix(num_anchors_max=100)`
2. `initialize_prior(anchor_centroids)`: P[A][B] = softmax(cosine_sim(A, B))
3. `record_transition(from_anchor, to_anchor)`: Update counts
4. `predict_next(current_anchor)`: Return argmax P[current][B]
5. `get_top_k_predictions(current_anchor, k)`: Return top-k most likely next anchors

**Acceptance:** Transition matrix produces non-trivial predictions after 5+ queries.

### Task 3.2: Wire Markov into Prefetch Pipeline

**File:** `src/hybrid_router.py` (MODIFY `_smart_prefetch`)

**What it does:**
1. Replace velocity-based `generate_predictions()` with Markov prediction
2. `predicted_anchors = markov.get_top_k_predictions(current_anchor, k=5)`
3. For each predicted anchor: prefetch its centroid's cloud neighborhood into Tier 2
4. Bandit decides admission (speculative init: μ̂=0.0, N=0)

**Acceptance:** Prefetch targets come from Markov, not velocity. Prediction accuracy > 0%.

### Task 3.3: Run Full Ablation

**Command:** Same benchmark command, three runs:
1. `parallel_hybrid` (Phase 1 only — Platt scaling)
2. `parallel_hybrid` (Phase 2 — + centroid anchors + warm-seed + bandit)
3. `parallel_hybrid` (Phase 3 — + Markov transitions)

**Acceptance:** Ablation table complete with nDCG, latency, prediction accuracy per row.

---

## PHASE 4: PAPER (Day 15-21)

### Task 4.1: Write CLEF Paper

**Structure:**
1. Abstract: Two-sentence pitch from THEORY.md §14.4
2. Introduction: Three-tier architecture + cognitive grounding
3. Related Work: ChronoCache, QVCache, Cortex, CaGR-RAG, bandit-cache
4. Method: Centroid anchors, Markov transitions, Platt calibration, bandit Tier 2
5. Evaluation: Ablation table + latency comparison
6. Discussion: Why velocity fails (cite Rieh & Xie, Jansen), why Markov works
7. Future Work: Spreading activation, monotonic convergence, image modality

### Task 4.2: Submit to CLEF 2026

**Deadline:** Check CLEF website. Target: June 2026.
**Venue:** CLEF 2026, Jena Germany, Sep 21-24.

---

## ABLATION TABLE (fill in as results arrive)

| Row | Configuration | nDCG@10 | Latency | Pred. Acc. | Status |
|---|---|---|---|---|---|
| 0 | Cloud Only | 0.790 | 199ms | — | DONE |
| 1 | Baseline Hybrid | 0.436 | 54ms | 0% | DONE |
| 2 | + Platt Scaling | ___ | ___ | 0% | PENDING |
| 3 | + Centroid Anchors + Bandit | ___ | ___ | ___ | PENDING |
| 4 | + Markov Transitions | ___ | ___ | ___ | PENDING |

---

*End of EXECUTION_PLAN.md v1. Last updated: 2026-04-19*
