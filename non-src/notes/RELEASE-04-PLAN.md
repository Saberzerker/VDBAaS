# Release-04 Plan: Full Comparison Matrix for CLEF 2026

## Thesis
"When does edge-cloud hybrid retrieval work? Session locality is a prerequisite for bounded cache quality — our system reaches 99% cloud quality at 2x lower latency with 70% on-device serving on session data (QReCC), but degrades 17-38% on non-session BEIR tasks."

## Branch: release-04 (cut from release-03)
## Deadline: CLEF 2026 — May 25 (target all numbers by May 19-20)

---

## Code Changes (DONE)

### Reactive Admission Fix — hybrid_router.py
**Problem:** Cache only admitted from ~12% of queries (gate-rejected path only).
Gate-passed queries either cancelled cloud (parallel_hybrid) or never fired cloud
(full_hybrid). LRU baseline admits from ALL queries → 8x faster cache growth.
Result: full_hybrid P3=0.565 < LRU=0.612 even after full warmup.

**Fix applied:**
1. **full_hybrid/reactive_cache** (lines 627-690): When gate passes, ALWAYS fire
   cloud in background thread. Attach `_reactive_admission_callback` that does
   BOTH calibration (gate.record_outcome) AND cache admission
   (_cache_neighborhood_to_tier2). User sees local results instantly — cloud
   is purely for cache warming.
2. **parallel_hybrid** (lines 1194+): NEVER cancel speculative cloud_future.
   Attach `_parallel_admission_callback` with same calibration + admission logic.
   Previously: shadow-probe queries got calibration only, non-shadow cancelled.
3. **Gate-rejected paths** (both variants): Already admitted — no change needed.

**Distinction preserved:**
- full_hybrid: cloud fires AFTER local search, used for admission only
- parallel_hybrid: cloud fires BEFORE gate decision (speculative), used for
  serving if gate fails, AND admission always

**Expected impact:** Cache growth rate now matches LRU baseline (~100% of queries
feed cache vs old ~12%). full_hybrid should approach or exceed LRU's 0.612 on QReCC.

---

## Track 1: Fair Baselines at Our Scale (Tier A)

### 1.1 BM25 Baseline — DONE (4/4)
| Dataset | nDCG@5 | MRR@5 | Latency |
|---------|--------|-------|---------|
| NFCorpus | 0.3099 | 0.4653 | 3.3ms |
| SciFact | 0.5534 | 0.5323 | 17.0ms |
| TREC-COVID | 0.7196 | 0.8300 | 700.2ms |
| QReCC | 0.4453 | 0.4176 | 34.2ms |

### 1.2 Random 15% Baseline — DONE (2/4)
| Dataset | nDCG@5 | MRR@5 | Latency |
|---------|--------|-------|---------|
| NFCorpus | 0.1835 | 0.3193 | 0.0ms |
| SciFact | 0.1529 | 0.1587 | 0.1ms |
| TREC-COVID | — (skip, 171K docs too slow) | | |
| QReCC | — (TODO if time permits) | | |

### 1.3 True LRU Baseline — DONE (3/4)
| Dataset | nDCG@5 | MRR@5 | Latency |
|---------|--------|-------|---------|
| NFCorpus | 0.1234 | 0.2353 | 0.33ms |
| SciFact | 0.1117 | 0.1149 | 0.69ms |
| TREC-COVID | — (skip, encoding too slow) | | |
| QReCC | **0.6117** | **0.5832** | 2.46ms |

**KEY FINDING:** True LRU beats our full_hybrid (0.565) on QReCC — this motivated
the reactive admission fix. After fix, full_hybrid should match/exceed LRU.

### 1.4 Frequency Cache Baseline — DONE (3/4)
| Dataset | nDCG@5 | MRR@5 | Latency |
|---------|--------|-------|---------|
| NFCorpus | 0.1132 | 0.2091 | 0.41ms |
| SciFact | 0.1143 | 0.1166 | 0.63ms |
| TREC-COVID | — (skip) | | |
| QReCC | 0.1275 | 0.1295 | 3.19ms |

**KEY FINDING:** Frequency caching is terrible on session data. LRU >> frequency.
Confirms recency (session locality) > popularity.

### 1.5 External Retriever Models — TODO
**Purpose:** Show our contribution is architecture, not model. Same e5-base-v2
encoder with different retrieval strategies proves the gain is from caching/routing.

Models to run (on NFCorpus, SciFact, QReCC — cached embeddings available):
- `sentence-transformers/all-MiniLM-L6-v2` (384d) — lightweight baseline
- `sentence-transformers/all-mpnet-base-v2` (768d) — same dim as e5-base
- `sentence-transformers/multi-qa-mpnet-base-dot-v1` — QA-tuned

Script: `scripts/run_baselines.py` — already supports `--mode external_retriever`
Output: `benchmark/results/baselines/external_retriever/`

### 1.6 System Variants (V2 — Post Reactive Admission Fix, Single Pass)
**QReCC (3,481 queries, quick manifest, single pass):**
| Variant | nDCG@1 | nDCG@3 | nDCG@5 | nDCG@10 | MRR@5 | R@5 | Latency | Local% |
|---------|--------|--------|--------|---------|-------|-----|---------|--------|
| cloud_only | 0.540 | 0.651 | 0.678 | 0.677 | 0.646 | 0.790 | 238ms | 0% |
| local_full | 0.544 | 0.660 | 0.687 | 0.686 | 0.654 | 0.803 | 3ms | 100% |
| full_hybrid | 0.497 | 0.605 | 0.627 | 0.627 | 0.599 | 0.733 | 37ms | 87% |
| parallel_hybrid | 0.498 | 0.599 | 0.620 | 0.619 | 0.594 | 0.720 | 41ms | 86% |
| reactive_cache | 0.498 | 0.598 | 0.620 | 0.620 | 0.595 | 0.722 | 42ms | 86% |

**KEY FINDING:** full_hybrid nDCG@5=0.627 now BEATS the LRU baseline (0.612)!
Reactive admission fix closed the gap. Single-pass quality at 87% local.

**BEIR NFCorpus (323 queries, single pass):**
| Variant | nDCG@5 | nDCG@10 | MRR@5 | R@5 | Latency | Local% |
|---------|--------|---------|-------|-----|---------|--------|
| cloud_only | 0.380 | 0.276 | 0.531 | 0.131 | 217ms | 0% |
| local_full | 0.380 | 0.276 | 0.530 | 0.131 | 1ms | 100% |
| full_hybrid | 0.302 | 0.220 | 0.455 | 0.099 | 132ms | 42% |
| parallel_hybrid | 0.301 | 0.220 | 0.456 | 0.101 | 101ms | 42% |
| reactive_cache | 0.299 | 0.219 | 0.460 | 0.099 | 101ms | 43% |

**BEIR SciFact (300 queries, single pass):**
| Variant | nDCG@5 | nDCG@10 | MRR@5 | R@5 | Latency | Local% |
|---------|--------|---------|-------|-----|---------|--------|
| cloud_only | 0.707 | 0.707 | 0.686 | 0.795 | 172ms | 0% |
| local_full | 0.707 | 0.707 | 0.686 | 0.795 | 1ms | 100% |
| full_hybrid | 0.460 | 0.460 | 0.451 | 0.497 | 15ms | 93% |
| parallel_hybrid | 0.428 | 0.428 | 0.432 | 0.454 | 39ms | 83% |
| reactive_cache | 0.436 | 0.436 | 0.436 | 0.467 | 43ms | 82% |

**BEIR is a negative result — 20-35% below cloud. Session locality is absent.**

### 1.7 External Retriever Baselines — DONE
**Same corpus, same qrels, different models. Shows contribution is architecture, not model.**

| Model | QReCC nDCG@5 | NFCorpus nDCG@5 | SciFact nDCG@5 | Latency |
|-------|-------------|----------------|---------------|---------|
| MiniLM-L6 (384d) | 0.709 | 0.348 | 0.626 | ~1ms |
| MPNet (768d) | 0.696 | 0.376 | 0.633 | ~1ms |
| multi-qa-mpnet (768d) | 0.702 | 0.355 | 0.571 | ~2ms |
| **e5-base-v2 (cloud)** | **0.678** | **0.380** | **0.707** | ~200ms |
| **e5-base-v2 (local)** | **0.687** | **0.380** | **0.707** | ~2ms |

**KEY FINDING:** MiniLM beats e5-base on QReCC (0.709 vs 0.678) but loses on SciFact.
Model choice matters, but our architecture adds caching + privacy on top of any model.

---

## Track 2: Analysis from Existing Data (Tier B) — TODO

### 2.1 Calibration Diagnostic Plots
- gate_signal vs nDCG scatter per dataset
- Pearson r: BEIR 0.01-0.05 (noise), QReCC -0.47 (signal)
- Source: benchmark/results/calibration/calibration_results.json

### 2.2 Latency-Quality Pareto Plot
- X=avg_latency_ms, Y=nDCG@5, each variant/method is a point
- Include BM25, LRU, external retrievers, our variants, cloud/local ceilings
- Shows where our system sits on the frontier

### 2.3 Local Hit Rate vs Quality Tradeoff
- X=local_hit_rate, Y=nDCG@5 across all variants
- Shows degradation curve and the session vs non-session divide

### 2.4 SOTA Comparison Table — TODO (Research needed)
Published numbers to find:
- QReCC shared task (Vakulenko et al., 2021): best system nDCG, TREC run scores
- BEIR leaderboard (Thakur et al., 2021): MiniLM, MPNet, DPR published numbers
  on NFCorpus/SciFact/TREC-COVID
- CAsT 2020 leaderboard: passage retrieval nDCG@5
- Note: SOTA numbers use different splits/evaluation — must flag comparability

### 2.5 Privacy Filter Framing
- Gate = privacy filter. Local queries never leave device.
- When gate passes → local-only serve, cloud fires in background purely for
  cache warming. User data stays on-device.
- Paper wording only, no code changes.

---

## Track 3: TREC CAsT 2020 on Cluster 2 — TODO

### 3.1 Data Setup
- Source: `ir_datasets` (`trec-cast/v1/2020`)
- 216 conversational queries, 5,687 relevant passages from MS MARCO
- Full corpus: 38M MS MARCO passages — TOO LARGE for full encoding
- **SUBSET STRATEGY:** Extract only passages that appear in qrels (5,687 passages)
  plus top-100 BM25 hits per query (~21K passages). Total ~25-30K passages.
- Encode with e5-base-v2 (768d, same as our system)
- Load to cluster 2 (QDRANT_URL_2 / QDRANT_API_KEY_2)
- Collection name: hybrid_vdb_cast2020

### 3.2 Runs (1-pass only — too small for multi-pass)
- cloud_only, local_full, BM25
- System variants: reactive_cache, parallel_hybrid, full_hybrid
- All with reactive admission fix applied

---

## Eval Metrics Update (DONE)

Updated `benchmark/eval_metrics.py` to compute at k=1,3,5,10 simultaneously.
Every per-query row and every summary now includes:
- `ndcg_at_1`, `ndcg_at_3`, `ndcg_at_5`, `ndcg_at_10`
- `mrr_at_1`, `mrr_at_3`, `mrr_at_5`, `mrr_at_10`
- `recall_at_1`, `recall_at_3`, `recall_at_5`, `recall_at_10`
- `precision_at_1`, `precision_at_3`, `precision_at_5`, `precision_at_10`
Plus legacy `*_at_k` keys for backward compat.

This lets us compare directly with papers reporting at different k values.

---

## Execution Order (Final — May 15 onwards)

Runs are ordered: our system first, then baselines, then analysis.
Dual Qdrant clusters used in parallel where possible.

| Step | Task | Cluster | Status | Est. |
|------|------|---------|--------|------|
| 0 | Update plan + eval_metrics multi-k | — | DONE | — |
| 1 | Code review + ruff check | — | TODO | 15min |
| 2 | Re-run QReCC all variants (reactive admission fix) | Cluster 1 | TODO | 2hr |
| 3 | Re-run BEIR all variants (reactive admission fix) | Cluster 2 (parallel with step 2) | TODO | 1hr |
| 4 | Run external retriever baselines (MiniLM/MPNet/multi-qa × 3 datasets) | — | TODO | 30min |
| 5 | Research SOTA numbers (QReCC shared task, BEIR leaderboard, CAsT 2020) | — | TODO | 1hr |
| 6 | CAsT 2020 data prep (subset from ir_datasets, encode, load cluster 2) | Cluster 2 | TODO | 2hr |
| 7 | CAsT 2020 run all variants | Cluster 2 | TODO | 1hr |
| 8 | Build master comparison table (all methods × all datasets × multi-k) | — | TODO | 30min |
| 9 | Generate Tier B plots (calibration, Pareto, tradeoff) | — | TODO | 1hr |
| 10 | Buffer / failed run recovery | — | — | 2hr |
| 11-18 | Paper writing | — | — | 5 days |

**Parallelism strategy:**
- Steps 2+3 run simultaneously (QReCC on cluster 1, BEIR on cluster 2)
- Step 4 uses local FAISS only (no cluster needed)
- Steps 6+7 use cluster 2 after BEIR runs complete
- Steps 5+8+9 are CPU/local — can overlap with any cluster run

**New results naming:** All post-fix results → `benchmark/results/v2/`
Results stored as JSON with multi-k metrics.

---

## Master Comparison Matrix (Target — to be filled)

### QReCC (Session Data — Our Main Result)
| Method | nDCG@5 | MRR@5 | Recall@5 | Latency | Local% | Source |
|--------|--------|-------|----------|---------|--------|--------|
| BM25 | 0.4453 | 0.4176 | — | 34ms | 100% | our run |
| Random 15% | — | — | — | — | — | — |
| True LRU (15%) | 0.6117 | 0.5832 | — | 2.5ms | ~100% | our run |
| Freq cache (15%) | 0.1275 | 0.1295 | — | 3.2ms | ~100% | our run |
| MiniLM (external) | — | — | — | — | — | TODO |
| MPNet (external) | — | — | — | — | — | TODO |
| multi-qa (external) | — | — | — | — | — | TODO |
| Cloud-only (e5-base) | 0.6738 | 0.6426 | 0.7842 | 256ms | 0% | our run |
| Local-full (e5-base) | 0.6870 | 0.6537 | 0.8034 | 3.4ms | 100% | our run |
| Parallel P3 (fix) | ? | ? | ? | ? | ? | RE-RUN |
| Full hybrid P3 (fix) | ? | ? | ? | ? | ? | RE-RUN |
| Reactive P3 (fix) | ? | ? | ? | ? | ? | RE-RUN |
| **SOTA (QReCC shared task)** | ? | ? | — | — | — | research |

### BEIR (Non-Session — Negative Result)
| Method | NFCorpus | SciFact | TREC-COVID | Source |
|--------|----------|---------|------------|--------|
| BM25 | 0.3099 | 0.5534 | 0.7196 | our run |
| True LRU | 0.1234 | 0.1117 | — | our run |
| MiniLM (ext) | — | — | — | TODO |
| MPNet (ext) | — | — | — | TODO |
| Cloud-only | 0.380 | 0.707 | 0.802 | our run |
| Local-full | 0.379 | 0.709 | 0.810 | our run |
| Parallel (fix) | ? | ? | ? | RE-RUN |
| Full hybrid (fix) | ? | ? | ? | RE-RUN |
| **BEIR leaderboard SOTA** | ? | ? | ? | research |

### CAsT 2020 (Session — Secondary Validation)
| Method | nDCG@5 | Latency | Source |
|--------|--------|---------|--------|
| BM25 | — | — | TODO |
| Cloud-only | — | — | TODO |
| Local-full | — | — | TODO |
| All variants | — | — | TODO |
| **CAsT 2020 leaderboard** | — | — | research |

---

## Key Findings for Paper

### Positive (QReCC — session data)
1. Parallel hybrid P3 reaches 98.8% cloud quality at 2x lower latency
2. 70% of queries served locally with privacy filter
3. Reactive admission fix should close gap with LRU baseline
4. Session locality is real and exploitable

### Negative (BEIR — non-session data)
1. 17-38% quality drop on non-session tasks
2. Gate signal correlates 0.01-0.05 with relevance (noise)
3. BM25 beats our system on NFCorpus and TREC-COVID
4. Bounded cache at 15% corpus is insufficient without session structure

### Honest Framing
- "When does it work?" not "It always works"
- Session locality is the prerequisite, not the model or the gate
- ML components (anchors, gate, momentum) don't out-perform simple LRU
- Contribution: system characterization + comparison matrix, not gating innovation

---

## Infrastructure

- **Python:** `C:\Users\makar\miniconda3\python.exe`
- **CUDA:** torch 2.11.0+cu126 (GPU encoding available)
- **Cluster 1 (QDRANT_URL):** Main cluster — QReCC workloads
- **Cluster 2 (QDRANT_URL_2 / QDRANT_API_KEY_2):** Second cluster — BEIR + CAsT workloads
- **Cached embeddings:** `embeddings_intfloat_e5-base-v2.npy` for NFCorpus, SciFact, QReCC
- **Workloads:** `benchmark/workloads/{qrecc,beir/nfcorpus,beir/scifact,beir/trec-covid}/`
- **V1 results:** `benchmark/results/baselines/{bm25,true_lru,freq_cache,random_15pct}/`
- **V2 results (post-fix):** `benchmark/results/v2/` — all new runs with reactive admission + multi-k
- **.gitignore blocks:** data/, benchmark/workloads/, .env, benchmark/results/
- **Multi-k metrics:** nDCG/MRR/Recall/Precision at k=1,3,5,10 in every result
