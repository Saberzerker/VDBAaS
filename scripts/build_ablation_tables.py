#!/usr/bin/env python3
"""
Build ablation tables from benchmark results.

Reads all result JSONs from benchmark/results/ablation/ and produces:
  1. Master CSV with all runs
  2. Baseline table (per-dataset)
  3. Gate sweep table (per-dataset, per-variant)
  4. Cross-dataset comparison table
  5. Best-gate selection table

Usage:
    python scripts/build_ablation_tables.py
    python scripts/build_ablation_tables.py --results-dir benchmark/results/ablation
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from collections import defaultdict

PROJECT = Path(__file__).parent.parent


def load_result(path: Path) -> dict:
    """Load a benchmark result JSON, extracting summary metrics."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"  [WARN] Failed to load {path}: {e}")
        return None

    summary = data.get("summary", {})
    config = data.get("config", {})

    return {
        # Identity
        "dataset": config.get("dataset", path.stem),
        "variant": config.get("variant", "unknown"),
        "gate_threshold": config.get("gate_threshold", config.get("gate_threshold_start")),
        "adaptive_gate": config.get("adaptive_gate", False),
        "step7_enabled": config.get("step7_enabled", False),
        "t1_percent": config.get("t1_percent"),
        "t2_percent": config.get("t2_percent"),

        # Quality metrics
        "ndcg_at_5": summary.get("mean_ndcg_at_5"),
        "ndcg_at_10": summary.get("mean_ndcg_at_10"),
        "mrr_at_5": summary.get("mean_mrr_at_5"),
        "mrr_at_10": summary.get("mean_mrr_at_10"),
        "recall_at_5": summary.get("mean_recall_at_5"),
        "recall_at_10": summary.get("mean_recall_at_10"),

        # System metrics
        "avg_latency_ms": summary.get("avg_latency_ms"),
        "local_hit_rate_pct": summary.get("local_hit_rate_pct"),
        "t1_hits": summary.get("t1_hits"),
        "t2_hits": summary.get("t2_hits"),
        "cloud_hits": summary.get("cloud_hits"),
        "total_queries": summary.get("total_queries"),

        # Anchor metrics
        "anchor_count_final": summary.get("anchor_count_final"),
        "t2_fill_rate_final": summary.get("t2_fill_rate_final"),

        # Proactive prefetch diagnostics
        "prefetch_attempts": summary.get("prefetch_attempts"),
        "prefetch_hits": summary.get("prefetch_hits"),
        "prefetch_hit_rate": summary.get("prefetch_hit_rate"),

        # Gate metrics
        "gate_threshold_start": summary.get("gate_threshold_start"),
        "gate_threshold_end": summary.get("gate_threshold_end"),

        # Source
        "source_file": str(path),
    }


def scan_results(results_dir: Path) -> list:
    """Scan all JSON files in results directory."""
    results = []
    for json_file in sorted(results_dir.rglob("*.json")):
        r = load_result(json_file)
        if r and r.get("total_queries"):
            results.append(r)
    return results


def fmt(val, digits=4):
    """Format a float for table display."""
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def fmt_pct(val, digits=1):
    """Format a percentage."""
    if val is None:
        return "—"
    return f"{val:.{digits}f}%"


def build_master_csv(results: list, output_path: Path):
    """Write master CSV with all results."""
    if not results:
        print("  No results to write.")
        return

    fieldnames = [
        "dataset", "variant", "gate_threshold", "adaptive_gate", "step7_enabled",
        "t1_percent", "t2_percent",
        "ndcg_at_5", "ndcg_at_10", "mrr_at_5", "mrr_at_10",
        "recall_at_5", "recall_at_10",
        "avg_latency_ms", "local_hit_rate_pct",
        "t1_hits", "t2_hits", "cloud_hits", "total_queries",
        "anchor_count_final", "t2_fill_rate_final",
        "prefetch_attempts", "prefetch_hits", "prefetch_hit_rate",
        "gate_threshold_start", "gate_threshold_end",
        "source_file",
    ]

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    print(f"  Master CSV: {output_path} ({len(results)} rows)")


def build_baseline_table(results: list, output_dir: Path):
    """Build per-dataset baseline tables."""
    baselines = [r for r in results if r["variant"] in
                  ("cloud_only", "local_full", "random_3pct", "t1_plus_cloud")]

    if not baselines:
        print("  No baseline results found.")
        return

    datasets = sorted(set(r["dataset"] for r in baselines))

    for ds in datasets:
        ds_baselines = [r for r in baselines if r["dataset"] == ds]
        ds_baselines.sort(key=lambda x: x["variant"])

        print(f"\n  === {ds.upper()} BASELINES ===")
        print(f"  {'Variant':20s} {'nDCG@5':>8s} {'nDCG@10':>8s} {'MRR@10':>8s} "
              f"{'Latency':>8s} {'Local%':>7s} {'Queries':>8s}")
        print(f"  {'—'*20} {'—'*8} {'—'*8} {'—'*8} {'—'*8} {'—'*7} {'—'*8}")

        for r in ds_baselines:
            print(f"  {r['variant']:20s} {fmt(r['ndcg_at_5']):>8s} {fmt(r['ndcg_at_10']):>8s} "
                  f"{fmt(r['mrr_at_10']):>8s} {fmt(r['avg_latency_ms'], 1):>8s} "
                  f"{fmt_pct(r['local_hit_rate_pct']):>7s} {r['total_queries']:>8d}")


def build_sweep_table(results: list, output_dir: Path):
    """Build per-dataset gate sweep tables."""
    sweep = [r for r in results if r["variant"] in
             ("full_hybrid", "parallel_hybrid", "reactive_cache")]

    if not sweep:
        print("  No sweep results found.")
        return

    datasets = sorted(set(r["dataset"] for r in sweep))
    variants = sorted(set(r["variant"] for r in sweep))

    for ds in datasets:
        for variant in variants:
            ds_var = [r for r in sweep if r["dataset"] == ds and r["variant"] == variant]
            ds_var.sort(key=lambda x: x.get("gate_threshold") or 0)

            if not ds_var:
                continue

            print(f"\n  === {ds.upper()} / {variant} GATE SWEEP ===")
            print(f"  {'Gate':>6s} {'nDCG@5':>8s} {'nDCG@10':>8s} {'MRR@10':>8s} "
                  f"{'Latency':>8s} {'Local%':>7s} {'Anchors':>8s} {'T2 Fill':>8s}")
            print(f"  {'—'*6} {'—'*8} {'—'*8} {'—'*8} {'—'*8} {'—'*7} {'—'*8} {'—'*8}")

            for r in ds_var:
                gate = r.get("gate_threshold", "—")
                print(f"  {str(gate):>6s} {fmt(r['ndcg_at_5']):>8s} {fmt(r['ndcg_at_10']):>8s} "
                      f"{fmt(r['mrr_at_10']):>8s} {fmt(r['avg_latency_ms'], 1):>8s} "
                      f"{fmt_pct(r['local_hit_rate_pct']):>7s} "
                      f"{fmt(r['anchor_count_final'], 0):>8s} "
                      f"{fmt(r['t2_fill_rate_final']):>8s}")


def build_best_gate_table(results: list, output_dir: Path):
    """Build best-gate selection table across datasets."""
    sweep = [r for r in results if r["variant"] in
             ("full_hybrid", "parallel_hybrid", "reactive_cache")]

    if not sweep:
        print("  No sweep results found.")
        return

    datasets = sorted(set(r["dataset"] for r in sweep))
    variants = sorted(set(r["variant"] for r in sweep))

    print(f"\n  === BEST GATE PER DATASET (by nDCG@5) ===")
    print(f"  {'Dataset':12s} {'Variant':20s} {'Best Gate':>10s} {'nDCG@5':>8s} "
          f"{'nDCG@10':>8s} {'Latency':>8s} {'Local%':>7s}")
    print(f"  {'—'*12} {'—'*20} {'—'*10} {'—'*8} {'—'*8} {'—'*8} {'—'*7}")

    for ds in datasets:
        for variant in variants:
            ds_var = [r for r in sweep if r["dataset"] == ds and r["variant"] == variant]
            if not ds_var:
                continue
            best = max(ds_var, key=lambda x: x.get("ndcg_at_5") or 0)
            print(f"  {ds:12s} {variant:20s} {str(best.get('gate_threshold', '—')):>10s} "
                  f"{fmt(best['ndcg_at_5']):>8s} {fmt(best['ndcg_at_10']):>8s} "
                  f"{fmt(best['avg_latency_ms'], 1):>8s} "
                  f"{fmt_pct(best['local_hit_rate_pct']):>7s}")


def build_cross_dataset_table(results: list, output_dir: Path):
    """Build cross-dataset comparison table (best gate per variant per dataset)."""
    baselines = [r for r in results if r["variant"] in
                  ("cloud_only", "local_full", "random_3pct", "t1_plus_cloud")]
    sweep = [r for r in results if r["variant"] in
             ("full_hybrid", "parallel_hybrid", "reactive_cache")]

    datasets = sorted(set(r["dataset"] for r in results))
    all_variants = ["cloud_only", "local_full", "random_3pct", "t1_plus_cloud",
                    "full_hybrid", "parallel_hybrid", "reactive_cache"]

    print(f"\n  === CROSS-DATASET COMPARISON (best gate for sweep variants) ===")
    header = f"  {'Variant':20s}"
    for ds in datasets:
        header += f" {ds:>12s}"
    print(header)
    print(f"  {'—'*20}" + f" {'—'*12}" * len(datasets))

    for variant in all_variants:
        row = f"  {variant:20s}"
        for ds in datasets:
            if variant in ("cloud_only", "local_full", "random_3pct", "t1_plus_cloud"):
                matches = [r for r in baselines if r["dataset"] == ds and r["variant"] == variant]
            else:
                matches = [r for r in sweep if r["dataset"] == ds and r["variant"] == variant]
                # Pick best gate
                if matches:
                    matches = [max(matches, key=lambda x: x.get("ndcg_at_5") or 0)]

            if matches:
                r = matches[0]
                row += f" {fmt(r['ndcg_at_5']):>12s}"
            else:
                row += f" {'—':>12s}"
        print(row)


def build_ablation_table(results: list, output_dir: Path):
    """Build the paper-ready ablation table (Table 1 from FINAL BENCHMARK PLAN)."""
    # For each dataset, show: cloud_only, local_full, t1_plus_cloud,
    # reactive_cache (best gate), full_hybrid (best gate), parallel_hybrid (best gate)
    datasets = sorted(set(r["dataset"] for r in results))

    print(f"\n  === PAPER ABLATION TABLE ===")
    print(f"  Each cell: nDCG@5 / nDCG@10 / latency_ms / local_hit%")
    print()

    # Header
    header = f"  {'Variant':20s}"
    for ds in datasets:
        header += f" | {ds:>30s}"
    print(header)
    print(f"  {'—'*20}" + f"-+-{'—'*30}" * len(datasets))

    # Baselines
    baseline_variants = ["cloud_only", "local_full", "t1_plus_cloud"]
    sweep_variants = ["reactive_cache", "full_hybrid", "parallel_hybrid"]

    for variant in baseline_variants + sweep_variants:
        row = f"  {variant:20s}"
        for ds in datasets:
            if variant in baseline_variants:
                matches = [r for r in results if r["dataset"] == ds and r["variant"] == variant]
            else:
                matches = [r for r in results if r["dataset"] == ds and r["variant"] == variant]
                if matches:
                    matches = [max(matches, key=lambda x: x.get("ndcg_at_5") or 0)]

            if matches:
                r = matches[0]
                gate_str = f"/g={r['gate_threshold']}" if r.get("gate_threshold") else ""
                cell = f"{fmt(r['ndcg_at_5'])}/{fmt(r['ndcg_at_10'])}/{fmt(r['avg_latency_ms'],1)}/{fmt_pct(r['local_hit_rate_pct'])}{gate_str}"
                row += f" | {cell:>30s}"
            else:
                row += f" | {'—':>30s}"
        print(row)


def main():
    parser = argparse.ArgumentParser(description="Build ablation tables from results")
    parser.add_argument(
        "--results-dir", type=str,
        default="benchmark/results/validation",
        help="Path to results directory (default: benchmark/results/validation)",
    )
    args = parser.parse_args()

    results_dir = PROJECT / args.results_dir

    print("=" * 80)
    print("ABLATION TABLE BUILDER")
    print("=" * 80)
    print(f"Scanning: {results_dir}")

    if not results_dir.exists():
        print(f"  ERROR: {results_dir} does not exist. Run benchmarks first.")
        sys.exit(1)

    results = scan_results(results_dir)
    print(f"  Found {len(results)} results")

    if not results:
        print("  No results found. Exiting.")
        sys.exit(0)

    # Build all tables
    output_dir = results_dir
    build_master_csv(results, output_dir / "master.csv")
    build_baseline_table(results, output_dir)
    build_sweep_table(results, output_dir)
    build_best_gate_table(results, output_dir)
    build_cross_dataset_table(results, output_dir)
    build_ablation_table(results, output_dir)

    print("\n" + "=" * 80)
    print("Done.")


if __name__ == "__main__":
    main()