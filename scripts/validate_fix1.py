#!/usr/bin/env python
"""Quick validation: NFCorpus T1=2% gate=0.90 after Fix 1/2/3."""
import sys, json, gc, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Patch config BEFORE importing benchmark
import src.config as cfg_module
cfg_module.GATE_INITIAL_THRESHOLD = 0.90
cfg_module.config.GATE_INITIAL_THRESHOLD = 0.90

from src.reranker import _hybrid_gate
_hybrid_gate.adaptive_threshold.threshold = 0.90
_hybrid_gate.adaptive_threshold._window.clear()
_hybrid_gate.adaptive_threshold._query_count = 0

import benchmark.benchmark_config as bcfg
bcfg.config.TIER1_PERCENT = 0.02
bcfg.config.TIER2_PERCENT = 0.15

# Use existing T1 seed from full_sweep_v2
perm_dir = PROJECT_ROOT / "benchmark" / "results" / "full_sweep_v2" / "nfcorpus" / "t1_0.02" / "permanent"
dyn_dir = PROJECT_ROOT / "benchmark" / "results" / "full_sweep_v2" / "nfcorpus" / "t1_0.02" / "dynamic"
bcfg.config.PERMANENT_DIR = perm_dir
bcfg.config.DYNAMIC_DIR = dyn_dir

# Clear dynamic
if dyn_dir.exists():
    for f in dyn_dir.glob("*"):
        if f.is_file():
            f.unlink()
dyn_dir.mkdir(parents=True, exist_ok=True)

manifest = str(PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus" / "queries_manifest.jsonl")

from benchmark.benchmark import HybridVDBBenchmark

bench = HybridVDBBenchmark(
    test_mode="full",
    manifest_file=manifest,
    top_k=5,
    variant="parallel_hybrid",
    collection_name="hybrid_vdb_beir_nfcorpus",
)

bench.initialize_vdb_system()
qids, qtexts, qembs, qtypes, eids, qmeta = bench.get_queries()
bench.validate_labeled_workload_alignment(eids)
bench.configure_anchor_system(qembs)

t0 = time.time()
bench.run_benchmark(qids, qtexts, qembs, qtypes, eids, qmeta)
elapsed = time.time() - t0

bench.router.wait_for_background_prefetch()
bench.local_vdb.save_state()
bench.analyze_results()

summary = bench.results.get("summary", {})
anchor = summary.get("anchor_system", {})

print("\n===== VALIDATION RESULTS =====")
print(f"Elapsed:  {elapsed:.1f}s")
print(f"nDCG@5:   {summary.get('mean_ndcg_at_k', 0):.4f}")
print(f"MRR@5:    {summary.get('mean_mrr_at_k', 0):.4f}")
print(f"Latency:  {summary.get('avg_latency', 0):.0f}ms")
print(f"Local%:   {summary.get('local_hit_rate', 0):.1f}%")
print(f"T1 hit:   {summary.get('tier1_hit_rate', 0):.1f}%")
print(f"T2 hit:   {summary.get('tier2_hit_rate', 0):.1f}%")
print(f"Pred acc: {summary.get('prediction_accuracy_pct', 0):.1f}%")
print("--- Anchor Stats ---")
print(f"Total:    {anchor.get('total_anchors', 0)}")
print(f"Types:    {anchor.get('anchor_types', {})}")
print(f"Avg rad:  {anchor.get('avg_radius', 0):.4f}")
print(f"Avg str:  {anchor.get('avg_strength', 0):.2f}")
print(f"Preds:    {anchor.get('active_predictions', 0)} active")
print(f"Hits:     {anchor.get('total_hits', 0)} / Misses: {anchor.get('total_misses', 0)}")
markov = anchor.get("markov", {})
print(f"Markov transitions: {markov.get('total_transitions', 0)}")
print(f"Markov unique src:  {markov.get('unique_sources', 0)}")
print(f"Markov sparsity:    {markov.get('sparsity', 0):.4f}")
print(f"Markov entropy:     {markov.get('avg_entropy', 0):.4f}")

# Save validation results
val_path = PROJECT_ROOT / "benchmark" / "results" / "fix1_validation.json"
val_path.parent.mkdir(parents=True, exist_ok=True)
with open(val_path, "w") as f:
    json.dump(
        {
            "elapsed_s": elapsed,
            "ndcg": summary.get("mean_ndcg_at_k", 0),
            "mrr": summary.get("mean_mrr_at_k", 0),
            "latency_ms": summary.get("avg_latency", 0),
            "local_pct": summary.get("local_hit_rate", 0),
            "t1_hit_pct": summary.get("tier1_hit_rate", 0),
            "t2_hit_pct": summary.get("tier2_hit_rate", 0),
            "prediction_accuracy_pct": summary.get("prediction_accuracy_pct", 0),
            "anchor_stats": anchor,
        },
        f,
        indent=2,
        default=str,
    )
print(f"\n[SAVE] {val_path}")

bench.router.shutdown()
