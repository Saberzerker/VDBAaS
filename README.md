# Hybrid VDB — Bounded Hybrid Retrieval with Anchor-and-Momentum Prefetching

Three-tier hybrid vector retrieval system for low-latency, privacy-preserving search over BEIR and QReCC benchmarks.

## Architecture

```
Query → [T1 Permanent (k-means, 3%)] → hit? → serve locally
              ↓ miss
        [T2 Dynamic (bounded cache)]  → hit? → serve locally
              ↓ miss
        [T3 Cloud (Qdrant)]           → fetch + cache neighborhood
```

- **T1**: K-means centroids from corpus, read-only, ~3% of corpus
- **T2**: Bounded LRU cache with anchor-driven predictive prefetch, ~15% capacity
- **T3**: Qdrant Cloud (canonical truth, fallback)

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/Saberzerker/new_vdb_testing.git
cd new_vdb_testing
git checkout release-03
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Add shared data (not in git)

Copy from shared Drive into project root:
- `.env` → project root
- `benchmark/workloads/` → `benchmark/workloads/`
- `data/workloads/` → `data/workloads/`

### 3. Seed cloud collections (one-time)

```bash
python scripts/seed_cloud.py --workload-dir benchmark/workloads/beir/nfcorpus
python scripts/seed_cloud.py --workload-dir benchmark/workloads/beir/scifact
python scripts/seed_cloud.py --workload-dir benchmark/workloads/beir/trec-covid
python scripts/seed_cloud.py --workload-dir benchmark/workloads/qrecc
```

### 4. Seed T1 permanent indices (one-time)

```bash
python scripts/seed_permanent_kmeans.py --workload-dir benchmark/workloads/beir/nfcorpus
python scripts/seed_permanent_kmeans.py --workload-dir benchmark/workloads/beir/scifact
python scripts/seed_permanent_kmeans.py --workload-dir benchmark/workloads/beir/trec-covid
python scripts/seed_permanent_kmeans.py --workload-dir benchmark/workloads/qrecc
```

### 5. Run benchmarks

```bash
# Easy way — per-dataset wrappers (handles dynamic/ cleanup automatically)
python scripts/run_nfcorpus.py              # all 7 variants, ~15 min
python scripts/run_scifact.py               # all 7 variants, ~15 min
python scripts/run_trec_covid.py --skip-baselines  # 5 variants, ~30 min
python scripts/run_qrecc.py --quick         # 5 variants, ~2.5h

# Single variant
python scripts/run_nfcorpus.py --variant cloud_only

# Collect results into table
python scripts/collect_results.py
```

## Variants

| Variant | Description | Cloud Access? |
|---------|-------------|---------------|
| `cloud_only` | Pure Qdrant cloud baseline | Yes |
| `parallel_hybrid` | T1+T2 local + cloud parallel, cosine gate | Yes |
| `full_hybrid` | T1+T2 local with confidence gate, cloud fallback | Yes |
| `reactive_cache` | T1+T2 local, reactive cache-only (no prefetch) | Yes |
| `local_only` | T1+T2 local, no cloud fallback | No |
| `local_full` | Brute-force over entire corpus (ablation ceiling) | Yes (fetch) |
| `random_3pct` | Random 3% sampling (ablation: proves seeding matters) | Yes (fetch) |

## Project Structure

```
src/
  anchor_system.py       # Competitive anchor assignment + Markov prediction
  cloud_client.py         # Qdrant Cloud client
  config.py               # Configuration (.env + defaults)
  hybrid_router.py        # Three-tier routing logic
  local_vdb.py            # FAISS-based T1+T2 local VDB
  markov_transitions.py   # Markov chain for anchor prediction
  metrics.py              # Thread-safe telemetry
  qdrant_ids.py           # Qdrant point ID handling
  quantization.py         # INT8 quantization support
  reranker.py              # Hybrid gate (alpha, threshold)
  semantic_cache.py       # Semantic clustering with drift detection
  storage_engine.py       # FAISS HNSW + flat index storage
  utils/
    embedding_model.py    # Sentence-transformers wrapper
    logger.py             # Logging setup
    time_utils.py         # Timing utilities

benchmark/
  benchmark.py            # Main benchmark orchestrator
  benchmark_config.py     # Paths, sizes, Qdrant credentials
  data_loader.py          # Dataset loading
  eval_metrics.py          # nDCG, MRR, Recall computation
  query_generator.py      # Query distribution generation
  visualizer.py            # Plot generation
  workload_utils.py       # Manifest/collection path resolution

scripts/
  run_nfcorpus.py         # NFCorpus benchmark wrapper
  run_scifact.py          # SciFact benchmark wrapper
  run_trec_covid.py       # TREC-COVID benchmark wrapper
  run_qrecc.py            # QReCC benchmark wrapper
  collect_results.py       # Extract metrics from all result dirs
  seed_cloud.py            # Seed Qdrant cloud collections
  seed_permanent_kmeans.py # Build T1 k-means indices
  prepare_beir_workload.py # Download + prepare BEIR datasets
  prepare_qrecc_corpus.py  # Download + prepare QReCC corpus
  per_turn_analysis.py     # Per-turn nDCG analysis for session data
```

## Configuration

Key parameters in `src/config.py` and `benchmark/benchmark_config.py`:

- `TIER1_PERCENT = 0.03` — T1 is 3% of corpus
- `TIER2_PERCENT = 0.15` — T2 capacity is 15% of corpus
- `EMBEDDING_MODEL = intfloat/e5-base-v2` — 768-dim embeddings
- `PREFETCH_ENABLED = True` — anchor-driven prefetch on/off

## License

Research use. See source files for details.