# Release-04 Plan: Full Comparison Matrix for CLEF 2026

## Thesis
"Bounded hybrid retrieval at 15% active corpus reaches the MiniLM quality ceiling at 2x lower latency, with a privacy filter that keeps 70% of queries on-device."

## Branch: release-04 (cut from release-03)

## Track 1: Fair Baselines at Our Scale (Tier A)

### 1.1 BM25 Baseline
- Pure keyword retrieval on our exact corpus + qrels
- Datasets: QReCC, NFCorpus, SciFact, TREC-COVID, CAsT 2020
- Tool: rank_bm25 on raw passage text
- Metric: nDCG@5, MRR@5, Recall@5

### 1.2 Random 15% Baseline
- Randomly sample 15% of corpus passages, build FAISS index, run retrieval
- Same datasets as BM25
- Proves: cache policy matters (random is garbage)

### 1.3 True LRU Baseline
- Pure recency-based eviction, no anchors, no semantic, no prefetch
- Proves: anchor contribution over naive caching

### 1.4 Frequency Cache Baseline
- Cache most-frequently-accessed passages from training split
- Proves: semantic caching > popularity-based caching

### 1.5 External Retriever Models (fair comparison, same corpus)
- DPR (facebook/dpr-multi-*, facebook/dpr-question_encoder-multiset-base)
- E5 (intfloat/e5-small-v2)
- MPNet (sentence-transformers/all-mpnet-base-v2)
- Run on BEIR datasets only (3 datasets x 3 models)
- Run on QReCC too (1 dataset x 3 models)
- All on same passages, same qrels, same eval = fair comparison

## Track 2: Analysis from Existing Data (Tier B)

### 2.1 Calibration Diagnostic Plots
- gate_signal vs nDCG scatter per dataset
- Signal correlation bar chart (BEIR vs QReCC)
- Source: benchmark/results/calibration/calibration_results.json

### 2.2 Latency-Quality Pareto Plot
- X=avg_latency_ms, Y=nDCG@5, each variant is a point
- Shows our system on Pareto frontier

### 2.3 Local Hit Rate vs Quality Tradeoff
- X=local_hit_rate, Y=nDCG@5 across all variants
- Shows degradation curve

### 2.4 SOTA Comparison Table
- QReCC shared task baselines (Vakulenko et al. 2021)
- CAsT 2020 leaderboard
- MiniLM ceiling acknowledgment

### 2.5 Privacy Filter Framing
- Gate = privacy filter. Local queries never leave device.
- Just paper wording, no code changes.

## Track 3: TREC CAsT 2020 on Cluster 2

### 3.1 Setup
- Download CAsT 2020 topics, qrels, corpus
- Encode passages with MiniLM (same encoder)
- Load to cluster 2 (QDRANT_URL_2 / QDRANT_API_KEY_2)
- Collection name: hybrid_vdb_cast2020

### 3.2 Runs
- cloud_only, local_full, BM25
- Our system variants: reactive_cache, parallel_hybrid, full_hybrid
- 1-pass (no multi-pass for CAsT, too small)

## Execution Order

| Day | Morning | Afternoon | Evening |
|-----|---------|-----------|---------|
| 1 | Build BM25 + Random 15% scripts | Build LRU + Freq scripts | Download CAsT data, start encoding |
| 2 | Run QReCC baselines (BM25, random, LRU, freq) | Load CAsT to cluster 2, run CAsT variants | Build external retriever scripts |
| 3 | Run BEIR external retrievers (DPR/E5/MPNet) | Run QReCC external retrievers | Start Tier B plots |
| 4 | Buffer / failed run recovery | Finish all plots + tables | All numbers done |
| 5-9 | Writing | Writing | Writing |
| 10 | Submit | | |

## Comparison Matrix Target

| Method | QReCC | CAsT | NFCorpus | SciFact | COVID | Latency |
|--------|-------|------|----------|---------|-------|---------|
| BM25 | ? | ? | ? | ? | ? | ~1ms |
| Random 15% | ? | ? | ? | ? | ? | ~3ms |
| True LRU | ? | - | ? | ? | ? | ~5ms |
| Freq cache | ? | - | ? | ? | ? | ~5ms |
| DPR | ? | - | ? | ? | ? | ~50ms |
| E5-small | ? | - | ? | ? | ? | ~50ms |
| MPNet | ? | - | ? | ? | ? | ~50ms |
| Cloud-only | 0.674 | ? | done | done | done | ~256ms |
| Local-full | 0.687 | ? | done | done | done | ~3ms |
| Reactive | 0.577 | ? | done | done | done | ~34ms |
| Parallel | 0.666 | ? | done | done | done | ~123ms |
| Full hybrid | 0.565 | ? | done | done | done | ~26ms |

## Python: C:\Users\makar\miniconda3\python.exe
## Cluster 2: QDRANT_URL_2 / QDRANT_API_KEY_2 from .env
