#!/usr/bin/env python3
"""Tier sizing sweep — vary Tier 1% and Tier 2% to find Pareto frontier.

Based on: Step 2 showed density-weighted medoid + gate=0.85 gives best quality
(nDCG=0.356) but low local hit rate (14.6%). This sweep tests whether larger
tiers improve local hits without sacrificing quality.

Design: 4 configurations, ~6 min each = ~25 min total.
  A: T1=3%, T2=15% (current baseline)
  B: T1=5%, T2=15% (double Tier 1)
  C: T1=3%, T2=25% (larger Tier 2)
  D: T1=5%, T2=25% (both larger)

Uses density-weighted medoid seeding and gate=0.85 for all runs.

Usage:
    python scripts/tier_sizing_sweep.py --collection nfcorpus
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


CONFIGURATIONS = [
    {"label": "A_t3_d15", "t1_pct": 0.03, "t2_pct": 0.15},
    {"label": "B_t5_d15", "t1_pct": 0.05, "t2_pct": 0.15},
    {"label": "C_t3_d25", "t1_pct": 0.03, "t2_pct": 0.25},
    {"label": "D_t5_d25", "t1_pct": 0.05, "t2_pct": 0.25},
]


def run_single_config(
    collection_name: str,
    manifest_file: str,
    t1_pct: float,
    t2_pct: float,
    gate_threshold: float,
    output_dir: Path,
    label: str,
) -> dict:
    """Run a single benchmark with specified tier sizes."""
    # Patch tier sizing
    import benchmark.benchmark_config as bcfg
    bcfg.config.TIER1_PERCENT = t1_pct
    bcfg.config.TIER2_PERCENT = t2_pct

    # Patch gate threshold
    import src.config as cfg
    cfg.GATE_INITIAL_THRESHOLD = gate_threshold

    from benchmark.benchmark import HybridVDBBenchmark

    bench = HybridVDBBenchmark(
        collection_name=collection_name,
        manifest_file=manifest_file,
        test_mode="full",
        variant="parallel_hybrid",
    )

    # Patch gate
    if hasattr(bench, "router") and hasattr(bench.router, "hybrid_gate"):
        bench.router.hybrid_gate.adaptive_threshold.threshold = gate_threshold

    results = bench.run()
    s = results.get("summary", {}) if results else {}

    entry = {
        "label": label,
        "t1_pct": t1_pct,
        "t2_pct": t2_pct,
        "gate_threshold": gate_threshold,
        "ndcg_at_5": s.get("mean_ndcg_at_k", 0),
        "mrr_at_5": s.get("mean_mrr_at_k", 0),
        "recall_at_5": s.get("mean_recall_at_k", 0),
        "success_at_1": s.get("mean_success_at_1", 0),
        "local_hit_rate": s.get("local_hit_rate", 0),
        "tier1_pct_actual": s.get("tier1_hit_rate", 0),
        "tier2_pct_actual": s.get("tier2_hit_rate", 0),
        "cloud_pct_actual": s.get("tier3_hit_rate", 0),
        "avg_latency_ms": s.get("avg_latency", 0),
    }

    # Save full results
    out_path = output_dir / f"{label}_results.json"
    if results:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", choices=["nfcorpus", "trec-covid"], default="nfcorpus")
    parser.add_argument("--gate", type=float, default=0.85)
    parser.add_argument("--configs", type=str, default=None,
                       help="Comma-separated config labels to run (e.g. 'A_t3_d15,B_t5_d15')")
    args = parser.parse_args()

    collection_map = {
        "nfcorpus": "hybrid_vdb_beir_nfcorpus",
        "trec-covid": "hybrid_vdb_beir_trec_covid",
    }
    manifest_map = {
        "nfcorpus": "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl",
        "trec-covid": "benchmark/workloads/beir/trec-covid/queries_manifest.jsonl",
    }

    output_dir = PROJECT_ROOT / "benchmark" / "results" / "tier_sizing_sweep" / args.collection
    output_dir.mkdir(parents=True, exist_ok=True)

    # Filter configs if specified
    configs = CONFIGURATIONS
    if args.configs:
        labels = set(args.configs.split(","))
        configs = [c for c in configs if c["label"] in labels]

    print(f"{'='*60}")
    print(f"TIER SIZING SWEEP — {args.collection}")
    print(f"Gate: {args.gate}, Configs: {len(configs)}")
    print(f"{'='*60}")

    results = []
    for i, config in enumerate(configs):
        print(f"\n{'='*60}")
        print(f"[{i+1}/{len(configs)}] {config['label']}: T1={config['t1_pct']*100:.0f}%, T2={config['t2_pct']*100:.0f}%")
        print(f"{'='*60}")
        t0 = time.time()

        try:
            entry = run_single_config(
                collection_name=collection_map[args.collection],
                manifest_file=manifest_map[args.collection],
                t1_pct=config["t1_pct"],
                t2_pct=config["t2_pct"],
                gate_threshold=args.gate,
                output_dir=output_dir,
                label=config["label"],
            )
            elapsed = time.time() - t0
            entry["elapsed_seconds"] = round(elapsed, 1)
            results.append(entry)
            print(f"\n  nDCG={entry['ndcg_at_5']:.4f}, local={entry['local_hit_rate']:.1f}%, "
                  f"latency={entry['avg_latency_ms']:.1f}ms, time={elapsed:.0f}s")
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append({"label": config["label"], "error": str(e)})

    # Summary
    print(f"\n{'='*60}")
    print("SWEEP SUMMARY")
    print(f"{'='*60}")
    print(f"{'Label':>12} {'T1%':>5} {'T2%':>5} {'nDCG@5':>8} {'Local%':>8} {'Lat(ms)':>8}")
    print("-" * 52)
    for r in results:
        if "error" not in r:
            print(f"{r['label']:>12} {r['t1_pct']*100:5.0f} {r['t2_pct']*100:5.0f} "
                  f"{r['ndcg_at_5']:8.4f} {r['local_hit_rate']:8.1f} {r['avg_latency_ms']:8.1f}")

    # Save
    sweep_path = output_dir / "sweep_summary.json"
    with open(sweep_path, "w") as f:
        json.dump({"collection": args.collection, "gate": args.gate, "results": results}, f, indent=2)
    print(f"\nSaved: {sweep_path}")


if __name__ == "__main__":
    main()
