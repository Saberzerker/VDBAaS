# VDBaaS: Hybrid Tiered Vector Database

A production-ready vector database system implementing a hybrid tiered architecture that optimizes for latency and cost through adaptive routing, intelligent prefetching, and dynamic caching across cloud and local storage.

## Core Components

The system is organized as follows:

### `src/` — Core Library
- **`hybrid_router.py`** — Main routing logic that dispatches queries between local tier-1 and cloud tier-2 based on query characteristics and cached anchor predictions
- **`storage_engine.py`** — FAISS-based local storage and persistence management
- **`anchor_system.py`** — Anchor clustering system for predictive routing and prefetching
- **`reranker.py`** — Hybrid gating mechanism for combining tier results
- **`semantic_cache.py`** — Dynamic query-adaptive caching layer
- **`cloud_client.py`** — Integration with Qdrant cloud backend
- **`markov_transitions.py`** — Session-aware state tracking for multi-turn queries
- **`quantization.py`** — Compression and quantization utilities
- **`config.py`** — Centralized configuration management
- **`metrics.py`** — Performance telemetry and logging

### `benchmark/` — Evaluation Framework
- **`benchmark.py`** — Main orchestrator for running experiments
- **`eval_metrics.py`** — nDCG, MRR, Recall, and latency calculations
- **`benchmark_config.py`** — Benchmark configuration and paths
- **`data_loader.py`** — Dataset loading (BEIR, QReCC, TREC-CAsT 2020)
- **`workloads/`** — Benchmark datasets (workload data and indices)
- **`results/`** — Benchmark output and metrics

### `scripts/` — Benchmark Runners
- **`run_*.py`** — Dataset-specific benchmark scripts (run_nfcorpus, run_cast2020, etc.)
- **`seed_*.py`** — Index initialization and setup scripts
- **`run_ablation_suite.py`** — Automated variant testing
- **`parallel_launch.py`** — Distributed benchmark execution

## Getting Started

### Installation
```bash
pip install -r requirements.txt
```

The system automatically downloads required embedding models and datasets on first use.

### Running Benchmarks

Run a single dataset benchmark:
```bash
python scripts/run_nfcorpus.py --variant full_hybrid
```

Run all benchmarks:
```bash
python scripts/run_all_benchmarks.py
```

Run ablation studies (test all variants):
```bash
python scripts/run_ablation_suite.py --dataset nfcorpus
```

### Reproducing Results

See the reference benchmark results in `benchmark/results/qrecc_medium_eviction_fix/` for example outputs. To reproduce:

```bash
python scripts/run_cast2020.py --variant full_hybrid
```

Results are saved to `benchmark/results/` with detailed metrics and logs.

## Key Features

- **Tiered Architecture**: Combines fast local FAISS indices with cost-effective cloud search
- **Adaptive Routing**: Predicts optimal tier based on historical query patterns (anchor system)
- **Prefetching**: Proactively loads predicted relevant docs to minimize cloud calls
- **Dynamic Caching**: Learns which queries benefit most from local caching
- **Session-Aware**: Tracks multi-turn conversation context for better routing
- **Configurable**: Easy to adjust tier sizes, cache policies, and routing thresholds

## Architecture Overview

```
Query Input
    |
Hybrid Router (adaptive decision)
    |- Local Tier-1 (FAISS) [fast, limited capacity]
    |   - Return if confident + cached results
    |- Cloud Tier-2 (Qdrant) [unlimited, higher latency]
    |   - Prefetch predicted results to cache
    |
Hybrid Reranker (combine & optimize results)
    |
Return Results
```

## Configuration

Core settings are in `src/config.py`:
- `CLOUD_ENABLED` — Enable/disable cloud tier
- `LOCAL_CAPACITY` — Size of tier-1 index
- `CACHE_SIZE` — Dynamic cache capacity
- `GATE_THRESHOLD` — Routing confidence threshold
- `ANCHOR_COUNT` — Number of anchor clusters for routing

## Project Structure

```
.
├── src/                    # Core library (clean, production code)
├── benchmark/              # Evaluation framework
├── scripts/                # Benchmark runners and utilities
├── non-src/                # Development artifacts (analysis, notes, full data)
│   ├── analysis/           # Analysis scripts and diagnostics
│   ├── notes/              # Session transcripts and work documentation
│   ├── paper/              # Paper materials
│   ├── data_full/          # Full workload data and indices
│   ├── models_cache/       # Pre-downloaded embedding models
│   └── benchmark_results_archive/  # Old benchmark runs
├── data/                   # Symlink to non-src/data_full/data (for convenience)
├── models/                 # Symlink to non-src/models_cache/models (for convenience)
└── requirements.txt        # Python dependencies
```

## CLEF Submission

For submission to CLEF, you can exclude the `non-src/` directory:

```bash
git archive --format=tar.gz -o vdbaas-submission.tar.gz HEAD -- \
  'src/' 'benchmark/' 'scripts/' 'README.md' 'requirements.txt'
```

This creates a clean submission with only the core code, documentation, and one reference benchmark result.

## Branches

- **`main`** — All CLEF 2026 work (system, benchmarks, submission materials).
- **`main-2`** — Changes from the ODI submission (ODI paper draft, NeurIPS-style figures and LaTeX, related benchmark/script updates). Branched from the work-in-progress anchor-decay and eviction fixes.

## License

See LICENSE file for details.
