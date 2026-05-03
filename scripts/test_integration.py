"""Quick integration test: 5 queries on NFCorpus with fixed anchors."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import src.config as cfg_module
import benchmark.benchmark_config as bcfg_module
from src.reranker import _hybrid_gate

# Save originals
orig = {
    "gate": cfg_module.GATE_INITIAL_THRESHOLD,
    "t1_pct": bcfg_module.config.TIER1_PERCENT,
    "t2_pct": bcfg_module.config.TIER2_PERCENT,
    "perm_dir": bcfg_module.config.PERMANENT_DIR,
    "dyn_dir": bcfg_module.config.DYNAMIC_DIR,
}

test_perm = PROJECT_ROOT / "benchmark" / "results" / "full_sweep_v2" / "nfcorpus" / "t1_0.03" / "permanent"
test_dyn = PROJECT_ROOT / "benchmark" / "results" / "full_sweep_v2" / "nfcorpus" / "t1_0.03" / "dynamic"

# Check if T1 seeded
index_files = list(test_perm.glob("*.index"))
if not index_files:
    print("T1 not seeded, seeding now...")
    import subprocess
    subprocess.run([
        sys.executable, str(PROJECT_ROOT / "scripts" / "seed_density_weighted.py"),
        "--collection-name", "hybrid_vdb_beir_nfcorpus",
        "--workload-dir", str(PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus"),
        "--permanent-dir", str(test_perm),
        "--tier1-size", "108",
    ], timeout=300)
else:
    print(f"T1 already seeded: {len(index_files)} index files")

# Patch config
cfg_module.GATE_INITIAL_THRESHOLD = 0.85
cfg_module.config.GATE_INITIAL_THRESHOLD = 0.85
bcfg_module.config.TIER1_PERCENT = 0.03
bcfg_module.config.TIER2_PERCENT = 0.15
bcfg_module.config.PERMANENT_DIR = test_perm
bcfg_module.config.DYNAMIC_DIR = test_dyn
_hybrid_gate.adaptive_threshold.threshold = 0.85
_hybrid_gate.adaptive_threshold._window.clear()

test_dyn.mkdir(parents=True, exist_ok=True)
for f in test_dyn.glob("*"):
    if f.is_file():
        f.unlink()

# Create benchmark
from benchmark.benchmark import HybridVDBBenchmark

bench = HybridVDBBenchmark(
    test_mode="full",
    manifest_file=str(PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus" / "queries_manifest.jsonl"),
    top_k=5,
    variant="parallel_hybrid",
    collection_name="hybrid_vdb_beir_nfcorpus",
)
bench.initialize_vdb_system()

# Load first 5 queries
from benchmark.query_generator import QueryGenerator
from benchmark.data_loader import DataLoader

dl = DataLoader()
qg = QueryGenerator(dl)
qids, qtexts, qvecs, qtypes, eids, qmeta = qg.load_manifest_queries(
    str(PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus" / "queries_manifest.jsonl"),
    limit=5,
)

bench.validate_labeled_workload_alignment(eids)
bench.configure_anchor_system(qvecs)

print(f"Anchor config: epsilon={bench.anchor_system._epsilon:.4f}, "
      f"max_radius={bench.anchor_system._max_radius:.4f}, "
      f"pred_threshold={bench.anchor_system._prediction_threshold:.4f}")

# Run 5 queries
for i in range(5):
    result = bench.router.search(
        query_vector=qvecs[i], query_id=qids[i], query_text=qtexts[i], k=5
    )
    src = result.get("source", "?")
    lat = result.get("latency_ms", 0)
    pred = result.get("prediction_hit", False)
    ids = result.get("ids", [])
    print(f"Q{i+1}: source={src}, lat={lat:.0f}ms, pred_hit={pred}, n_results={len(ids)}")

bench.router.wait_for_background_prefetch()

# Check anchor stats
stats = bench.anchor_system.get_anchor_stats()
print(f"\nAnchors: {stats['total_anchors']}, types={stats['anchor_types']}")
print(f"Prediction accuracy: {stats['prediction_accuracy']:.1f}%")
print(f"Avg radius: {stats['avg_radius']:.4f}")
print(f"Markov transitions: {stats['markov']['total_transitions']}")
print(f"Markov pairs: {stats['markov']['n_transition_pairs']}")

# Cleanup
bench.router.shutdown()
cfg_module.GATE_INITIAL_THRESHOLD = orig["gate"]
cfg_module.config.GATE_INITIAL_THRESHOLD = orig["gate"]
bcfg_module.config.TIER1_PERCENT = orig["t1_pct"]
bcfg_module.config.TIER2_PERCENT = orig["t2_pct"]
bcfg_module.config.PERMANENT_DIR = orig["perm_dir"]
bcfg_module.config.DYNAMIC_DIR = orig["dyn_dir"]
_hybrid_gate.adaptive_threshold.threshold = orig["gate"]

print("\nINTEGRATION TEST PASSED")
