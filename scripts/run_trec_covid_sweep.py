#!/usr/bin/env python
"""TREC-COVID gate sweep using pre-seeded T1 index."""
import gc, json, sys, time
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Use optuna_t0 index (3769 medoids, ~2.2% of 171K corpus)
T1_DIR = PROJECT_ROOT / "benchmark" / "results" / "full_sweep_v2" / "trec-covid" / "optuna_t0" / "permanent"
RESULTS_DIR = PROJECT_ROOT / "benchmark" / "results" / "full_sweep_v2" / "trec-covid"
MANIFEST = PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "trec-covid" / "queries_manifest.jsonl"
COLLECTION = "hybrid_vdb_beir_trec_covid"
T1_PCT = 0.022  # 3769/171332
T2_PCT = 0.15
GATES = [0.80, 0.84, 0.85, 0.88, 0.90, 0.92, 0.95]


def clear_directory(path):
    if path.exists():
        for f in path.glob("*"):
            if f.is_file():
                f.unlink()


def run_single(gate, run_tag):
    import src.config as cfg_module
    from src.reranker import _hybrid_gate
    import benchmark.benchmark_config as bcfg_module

    original_gate = cfg_module.GATE_INITIAL_THRESHOLD
    cfg_module.GATE_INITIAL_THRESHOLD = gate
    cfg_module.config.GATE_INITIAL_THRESHOLD = gate
    _hybrid_gate.adaptive_threshold.threshold = gate
    _hybrid_gate.adaptive_threshold._window.clear()
    _hybrid_gate.adaptive_threshold._query_count = 0

    orig_t1 = bcfg_module.config.TIER1_PERCENT
    orig_t2 = bcfg_module.config.TIER2_PERCENT
    orig_perm = bcfg_module.config.PERMANENT_DIR
    orig_dyn = bcfg_module.config.DYNAMIC_DIR
    bcfg_module.config.TIER1_PERCENT = T1_PCT
    bcfg_module.config.TIER2_PERCENT = T2_PCT
    bcfg_module.config.PERMANENT_DIR = T1_DIR
    dyn_dir = RESULTS_DIR / f"dynamic_{run_tag}"
    dyn_dir.mkdir(parents=True, exist_ok=True)
    clear_directory(dyn_dir)
    bcfg_module.config.DYNAMIC_DIR = dyn_dir

    try:
        from benchmark.benchmark import HybridVDBBenchmark
        bench = HybridVDBBenchmark(
            test_mode="full", manifest_file=str(MANIFEST),
            top_k=5, variant="parallel_hybrid", collection_name=COLLECTION,
        )
        bench.initialize_vdb_system()
        qids, qtexts, qvecs, qtypes, eids, qmeta = bench.get_queries()
        bench.validate_labeled_workload_alignment(eids)
        bench.configure_anchor_system(qvecs)
        bench.run_benchmark(qids, qtexts, qvecs, qtypes, eids, qmeta)
        bench.router.wait_for_background_prefetch()
        bench.analyze_results()

        summary = bench.results.get("summary", {})
        result = {
            "ndcg": summary.get("mean_ndcg_at_k", 0.0),
            "mrr": summary.get("mean_mrr_at_k", 0.0),
            "latency": summary.get("avg_latency", 0.0),
            "local_pct": summary.get("local_hit_rate", 0.0),
            "t1_hit_pct": summary.get("tier1_hit_rate", 0.0),
            "t2_hit_pct": summary.get("tier2_hit_rate", 0.0),
            "prediction_accuracy": summary.get("prediction_accuracy_pct", 0.0),
            "anchor_stats": summary.get("anchor_system", {}),
        }

        # Save individual metrics
        metrics_dir = RESULTS_DIR / "individual_runs" / run_tag
        metrics_dir.mkdir(parents=True, exist_ok=True)
        with open(metrics_dir / "metrics.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        bench.router.shutdown()
        del bench
        gc.collect()
        return result
    finally:
        cfg_module.GATE_INITIAL_THRESHOLD = original_gate
        cfg_module.config.GATE_INITIAL_THRESHOLD = original_gate
        _hybrid_gate.adaptive_threshold.threshold = original_gate
        bcfg_module.config.TIER1_PERCENT = orig_t1
        bcfg_module.config.TIER2_PERCENT = orig_t2
        bcfg_module.config.PERMANENT_DIR = orig_perm
        bcfg_module.config.DYNAMIC_DIR = orig_dyn


def main():
    print(f"TREC-COVID gate sweep: T1={T1_PCT:.3f} (3769 medoids), T2={T2_PCT:.0%}")
    print(f"Gates: {GATES}")
    print(f"T1 index: {T1_DIR}")

    all_results = {}
    best_ndcg = 0.0
    best_gate = 0.0

    for gate in GATES:
        tag = f"t1_{T1_PCT:.3f}_gate_{gate:.2f}"
        print(f"\n--- gate={gate:.2f} ---")
        result = run_single(gate, tag)
        all_results[gate] = result
        ndcg = result["ndcg"]
        lat = result["latency"]
        local = result["local_pct"]
        print(f"  nDCG={ndcg:.4f} MRR={result['mrr']:.4f} lat={lat:.0f}ms local={local:.1f}%")
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            best_gate = gate

    print(f"\n{'='*60}")
    print(f"BEST: gate={best_gate:.2f} nDCG={best_ndcg:.4f}")
    print(f"{'='*60}")

    summary = {
        "corpus": "trec-covid",
        "sweep_type": "gate_sweep_fixed_t1",
        "t1_percent": T1_PCT,
        "t2_percent": T2_PCT,
        "best_gate": best_gate,
        "best_ndcg": best_ndcg,
        "all_results": {f"gate_{g:.2f}": r for g, r in all_results.items()},
        "timestamp": time.time(),
    }
    with open(RESULTS_DIR / "gate_sweep_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"[SAVE] {RESULTS_DIR / 'gate_sweep_summary.json'}")


if __name__ == "__main__":
    main()
