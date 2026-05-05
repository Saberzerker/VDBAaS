
# ⚡ Hybrid VDB  
**Bounded Hybrid Retrieval with Anchor & Momentum Prefetching**

A three-tier hybrid vector retrieval system for **low-latency, privacy-aware search**, evaluated on BEIR and QReCC benchmarks.

---

## 🧠 Overview

Hybrid VDB combines:
- **Local retrieval (fast)**
- **Cloud retrieval (accurate)**
- **Adaptive routing (learned calibration)**

to achieve **cloud-level quality at edge latency**.

---

## 🏗️ Architecture

```

Query → [T1 Permanent (k-means, 3%)] → hit? → serve locally
↓ miss
[T2 Dynamic (bounded cache)]  → hit? → serve locally
↓ miss
[T3 Cloud (Qdrant)]           → fetch + cache neighborhood

````

### Tiers

- **T1 (Permanent Index)**  
  - K-means seeded  
  - ~3% of corpus  
  - Read-only, high-quality representatives  

- **T2 (Dynamic Cache)**  
  - Bounded LRU  
  - Anchor-driven predictive prefetch  
  - ~15% capacity  

- **T3 (Cloud)**  
  - Qdrant Cloud  
  - Canonical ground truth  
  - Fallback + supervision signal  

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/Saberzerker/new_vdb_testing.git
cd new_vdb_testing
git checkout release-03

python -m venv .venv
.venv\Scripts\activate   # Windows
pip install -r requirements.txt
````

---

### 2. Add Shared Data (not in repo)

Copy into project root:

```
.env
benchmark/workloads/
data/workloads/
```

---

### 3. Seed Cloud (one-time)

```bash
python scripts/seed_cloud.py --workload-dir benchmark/workloads/beir/nfcorpus
python scripts/seed_cloud.py --workload-dir benchmark/workloads/beir/scifact
python scripts/seed_cloud.py --workload-dir benchmark/workloads/beir/trec-covid
python scripts/seed_cloud.py --workload-dir benchmark/workloads/qrecc
```

---

### 4. Build T1 Indices (one-time)

```bash
python scripts/seed_permanent_kmeans.py --workload-dir benchmark/workloads/beir/nfcorpus
python scripts/seed_permanent_kmeans.py --workload-dir benchmark/workloads/beir/scifact
python scripts/seed_permanent_kmeans.py --workload-dir benchmark/workloads/beir/trec-covid
python scripts/seed_permanent_kmeans.py --workload-dir benchmark/workloads/qrecc
```

---

### 5. Run Benchmarks

#### Full Runs

```bash
python scripts/run_nfcorpus.py              # ~15 min
python scripts/run_scifact.py               # ~15 min
python scripts/run_trec_covid.py --skip-baselines  # ~30 min
python scripts/run_qrecc.py --quick         # ~2.5h
```

#### Single Variant

```bash
python scripts/run_nfcorpus.py --variant cloud_only
```

#### Collect Results

```bash
python scripts/collect_results.py
```

---

## 🔬 Variants

| Variant           | Description                          | Cloud  |
| ----------------- | ------------------------------------ | -----  |
| `cloud_only`      | Pure cloud baseline                  | ✅     |
| `parallel_hybrid` | Local + cloud parallel (cosine gate) | ✅     |
| `full_hybrid`     | Adaptive routing + fallback          | ✅     |
| `reactive_cache`  | No predictive prefetch               | ✅     |
| `local_only`      | Fully local                          | ❌     |
| `local_full`      | Full corpus brute force (ceiling)    | ❌     | [Requires Cloud for intial seeding of entire corpus]
| `random_3pct`     | Random subset (ablation)             | ✅     |

---

## 📁 Project Structure

```
src/
  hybrid_router.py        # Core routing logic
  local_vdb.py            # FAISS-based local index
  cloud_client.py         # Qdrant integration
  anchor_system.py        # Anchor clustering + prediction
  reranker.py             # Hybrid gating
  semantic_cache.py       # Dynamic clustering
  storage_engine.py       # FAISS storage
  metrics.py              # Telemetry

benchmark/
  benchmark.py            # Orchestrator
  eval_metrics.py         # nDCG, MRR, Recall
  data_loader.py          # Dataset handling

scripts/
  run_*.py                # Benchmark runners
  seed_*.py               # Index + cloud setup
  collect_results.py      # Result aggregation
  per_turn_analysis.py    # Session analysis
```

---

## ⚙️ Configuration

Defined in `src/config.py` and `benchmark/benchmark_config.py`:

```python
TIER1_PERCENT = 0.03
TIER2_PERCENT = 0.15
EMBEDDING_MODEL = "intfloat/e5-base-v2"
PREFETCH_ENABLED = True
```

---

## 📊 Key Characteristics

* Sub-5ms local retrieval latency
* Adaptive hybrid routing (no manual thresholds)
* Session-aware predictive caching
* Works across BEIR + QReCC

---

## 📄 Status

Paper under preparation for **CLEF 2026**.

---

## 📜 License

Research use only.
