#!/usr/bin/env python3
"""Gate threshold calibration sweep.

Runs parallel_hybrid benchmark at different initial gate thresholds
to find the optimal starting point for each corpus.

Based on: corpus shape profiling shows 0.90 blocks 98% of local serving
on NFCorpus. This sweep empirically confirms the optimal threshold.

Usage:
    python scripts/gate_threshold_sweep.py --collection nfcorpus
    python scripts/gate_threshold_sweep.py --collection trec-covid
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_single_threshold(
    collection_name: str,
    manifest_file: str,
    threshold: float,
    output_dir: str,
) -> dict:
    """Run a single benchmark with a given initial threshold."""
    # Patch config before importing benchmark
    import src.config as cfg
    original = cfg.GATE_INITIAL_THRESHOLD
    cfg.GATE_INITIAL_THRESHOLD = threshold

    # Also reset any cached imports
    if hasattr(cfg, '_gate_threshold'):
        cfg._gate_threshold = threshold

    from benchmark.benchmark import HybridVDBBenchmark

    bench = HybridVDBBenchmark(
        collection_name=collection_name,
        manifest_file=manifest_file,
        test_mode="full",
        variant="parallel_hybrid",
    )

    # Patch the gate threshold in the router's hybrid gate
    if hasattr(bench, 'router') and hasattr(bench.router, 'hybrid_gate'):
        bench.router.hybrid_gate.adaptive_threshold.threshold = threshold

    results = bench.run()
    summary = results.get("summary", {})

    # Restore
    cfg.GATE_INITIAL_THRESHOLD = original

    # Save
    out_path = Path(output_dir) / f"threshold_{threshold:.2f}_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", choices=["nfcorpus", "trec-covid"], required=True)
    parser.add_argument("--thresholds", nargs="+", type=float,
                       default=[0.70, 0.75, 0.80, 0.85, 0.90])
    args = parser.parse_args()

    collection_map = {
        "nfcorpus": "hybrid_vdb_beir_nfcorpus",
        "trec-covid": "hybrid_vdb_beir_trec_covid",
    }
    manifest_map = {
        "nfcorpus": "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl",
        "trec-covid": "benchmark/workloads/beir/trec-covid/queries_manifest.jsonl",
    }

    collection_name = collection_map[args.collection]
    manifest_file = manifest_map[args.collection]
    output_dir = PROJECT_ROOT / "benchmark" / "results" / "gate_sweep" / args.collection
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for threshold in args.thresholds:
        print(f"\n{'='*60}")
        print(f"Running threshold={threshold:.2f}")
        print(f"{'='*60}")
        t0 = time.time()

        try:
            summary = run_single_threshold(
                collection_name=collection_name,
                manifest_file=manifest_file,
                threshold=threshold,
                output_dir=str(output_dir),
            )
            elapsed = time.time() - t0

            entry = {
                "threshold": threshold,
                "ndcg_at_10": summary.get("mean_ndcg_at_k", 0),
                "mrr_at_10": summary.get("mean_mrr_at_k", 0),
                "local_hit_rate": summary.get("local_hit_rate", 0),
                "avg_latency": summary.get("avg_latency", 0),
                "tier1_pct": summary.get("tier1_percentage", 0),
                "tier2_pct": summary.get("tier2_percentage", 0),
                "cloud_pct": summary.get("cloud_percentage", 0),
                "final_gate_threshold": None,
                "elapsed_seconds": round(elapsed, 1),
            }

            # Try to get final gate threshold from benchmark results
            # (AdaptiveThreshold may have adjusted it)
            result_path = output_dir / f"threshold_{threshold:.2f}_results.json"
            if result_path.exists():
                with open(result_path) as f:
                    full_results = json.load(f)
                gate_status = full_results.get("metrics", {}).get("gate_threshold_status", {})
                entry["final_gate_threshold"] = gate_status.get("threshold")

            results.append(entry)
            print(f"  nDCG={entry['ndcg_at_10']:.4f}, local={entry['local_hit_rate']:.1f}%, "
                  f"latency={entry['avg_latency']:.1f}ms, time={elapsed:.1f}s")

        except Exception as e:
            print(f"  FAILED: {e}")
            results.append({"threshold": threshold, "error": str(e)})

    # Summary
    print(f"\n{'='*60}")
    print("SWEEP SUMMARY")
    print(f"{'='*60}")
    print(f"{'Threshold':>10} {'nDCG@10':>10} {'Local%':>8} {'Latency':>10}")
    print("-" * 42)
    for r in results:
        if "error" not in r:
            print(f"{r['threshold']:10.2f} {r['ndcg_at_10']:10.4f} "
                  f"{r['local_hit_rate']:8.1f} {r['avg_latency']:10.1f}")

    # Save sweep summary
    sweep_path = output_dir / "sweep_summary.json"
    with open(sweep_path, "w") as f:
        json.dump({"collection": args.collection, "results": results}, f, indent=2)
    print(f"\nSaved to {sweep_path}")


if __name__ == "__main__":
    main()
