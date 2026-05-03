"""Quick single-threshold benchmark runner.
Usage: python scripts/quick_threshold_run.py 0.80 nfcorpus
"""
import sys
sys.path.insert(0, ".")

import src.config as cfg

threshold = float(sys.argv[1]) if len(sys.argv) > 1 else 0.80
collection = sys.argv[2] if len(sys.argv) > 2 else "nfcorpus"

cfg.GATE_INITIAL_THRESHOLD = threshold

from benchmark.benchmark import HybridVDBBenchmark

collection_map = {
    "nfcorpus": "hybrid_vdb_beir_nfcorpus",
    "trec-covid": "hybrid_vdb_beir_trec_covid",
    "scifact": "hybrid_vdb_beir_scifact",
}
manifest_map = {
    "nfcorpus": "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl",
    "trec-covid": "benchmark/workloads/beir/trec-covid/queries_manifest.jsonl",
    "scifact": "benchmark/workloads/beir/scifact/queries_manifest.jsonl",
}

bench = HybridVDBBenchmark(
    collection_name=collection_map[collection],
    manifest_file=manifest_map[collection],
    test_mode="full",
    variant="parallel_hybrid",
)

if hasattr(bench, "router") and hasattr(bench.router, "hybrid_gate"):
    bench.router.hybrid_gate.adaptive_threshold.threshold = threshold

results = bench.run()
s = results.get("summary", {})

print(f"\n{'='*50}")
print(f"THRESHOLD={threshold:.2f} RESULTS ({collection})")
print(f"{'='*50}")
for key in [
    "mean_ndcg_at_k", "mean_mrr_at_k", "local_hit_rate",
    "avg_latency", "tier1_hit_rate", "tier2_hit_rate", "tier3_hit_rate",
]:
    val = s.get(key, "N/A")
    if isinstance(val, float):
        print(f"  {key}: {val:.4f}")
    else:
        print(f"  {key}: {val}")

gate_status = results.get("metrics", {}).get("gate_threshold_status", {})
if gate_status:
    print(f"  final_gate_threshold: {gate_status.get('threshold', 'N/A')}")
    print(f"  gate_precision: {gate_status.get('recent_precision', 'N/A')}")
