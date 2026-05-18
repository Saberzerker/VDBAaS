#!/usr/bin/env python3
"""
Comprehensive ablation benchmark suite.

Runs the full FINAL BENCHMARK PLAN:
  Phase 1a: Baselines (cloud_only, local_full, random_3pct, t1_plus_cloud) × 4 datasets
  Phase 1b: Gate sweep (full_hybrid, parallel_hybrid, reactive_cache) × 9 thresholds × 4 datasets

Uses 6 Qdrant clusters in parallel. Each run is dispatched to the next available cluster.

Usage:
    # Full suite (baselines + sweep)
    python scripts/run_ablation_suite.py

    # Baselines only
    python scripts/run_ablation_suite.py --phase baselines

    # Sweep only
    python scripts/run_ablation_suite.py --phase sweep

    # Specific datasets/variants
    python scripts/run_ablation_suite.py --datasets nfcorpus scifact --variants full_hybrid

    # Dry run (print plan, don't execute)
    python scripts/run_ablation_suite.py --dry-run

Output structure:
    benchmark/results/ablation/
    ├── baselines/
    │   ├── {dataset}_{variant}.json
    │   └── ...
    ├── sweep/
    │   ├── {dataset}_{variant}_gate{XXX}.json
    │   └── ...
    └── master.csv
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import as_completed
from datetime import datetime
from pathlib import Path

PROJECT = Path(__file__).parent.parent
PYTHON = r"C:\Users\makar\miniconda3\python.exe"

# ─── Cluster definitions ───────────────────────────────────────────────────────
CLUSTERS = [
    {
        "id": "cluster-1",
        "name": "Saberzerker",
        "url": "https://6745991f-e95e-4e07-8dfe-87acb7305012.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZmMwZTc4NTEtZmUxYi00NGU5LWJhZjQtNTYwZWM0M2Q3MWQ0In0.FcldBhadRIChav4kskFGJYUaMOHlSJInTYJ6e_nfwms",
    },
    {
        "id": "cluster-2",
        "name": "makarand0211",
        "url": "https://c31bd572-4233-4447-a0f8-bf2b2b879258.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6Y2NkNzkzNzItNTEwYy00ZGQ5LWI4OGItOTZjMzE3OTkyOTczIn0.V2iQIGEAouaW-Z5sg8pCO0vl2bBMvgxv_VDMWWAA0es",
    },
    {
        "id": "cluster-3",
        "name": "6091mak",
        "url": "https://6a98c5fa-388d-4807-b967-a7db97f9e31e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ODhiMmU2NzQtOWJhMy00NTQ5LWI5NjgtNzZiZTQzN2YyNDY5In0.NXuumo13SuEEoo_ISZ61PtHBDZL6lJcT6OWYvGSPi2c",
    },
    {
        "id": "cluster-4",
        "name": "PES1202201299",
        "url": "https://4ecdc2ff-ba3a-46cf-b8a4-59efcb589ab3.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NTdmYWE4YTgtMDFkYy00NWNmLWEwOTQtMTA1ZjI3MDM3ZGVjIn0.44ZpuKeF7Fw63zmWVfMilYl2j1kJDNA3GHHgZC17Tg8",
    },
    {
        "id": "cluster-5",
        "name": "roithisyear",
        "url": "https://191f45e7-f706-416d-b0b6-d7cd1ac88ecb.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZDZjNjUxYjMtNGVjOC00ZGQzLTg1ZjUtYWIxZDRhZjIyMGMwIn0.XaUb6nsacv9HBLvDhzzYN7XFhWfO5aMBx7De8p9p4lc",
    },
    {
        "id": "cluster-6",
        "name": "spammak",
        "url": "https://f1343199-5b6d-4d58-bd0e-64e6ca2aa76e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NjdjZDJiNjYtY2Q0Mi00YzQ4LTkyYjQtMjU2YzhjZTU0MWY2In0.kZ7OPMDkZofAYYlQgXlhUbH95FySZ_46Ey8h0LdnURc",
    },
]

# ─── Dataset definitions ───────────────────────────────────────────────────────
# Each dataset: (short_name, collection_name, manifest_path)
DATASETS = {
    "nfcorpus": {
        "collection": "hybrid_vdb_beir_nfcorpus",
        "manifest": "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl",
        "workload_dir": "data/workloads/beir/nfcorpus",
        "est_minutes": 3,
    },
    "scifact": {
        "collection": "hybrid_vdb_beir_scifact",
        "manifest": "benchmark/workloads/beir/scifact/queries_manifest.jsonl",
        "workload_dir": "data/workloads/beir/scifact",
        "est_minutes": 3,
    },
    "trec-covid": {
        "collection": "hybrid_vdb_beir_trec-covid",
        "manifest": "benchmark/workloads/beir/trec-covid/queries_manifest.jsonl",
        "workload_dir": "data/workloads/beir/trec-covid",
        "est_minutes": 30,
    },
    "qrecc": {
        "collection": "hybrid_vdb_qrecc",
        "manifest": "benchmark/workloads/qrecc/session_manifest_quick.jsonl",
        "workload_dir": "data/workloads/qrecc",
        "est_minutes": 30,
    },
}

# ─── Baseline variants (no gate threshold needed) ──────────────────────────────
BASELINE_VARIANTS = ["cloud_only", "local_full", "random_3pct", "t1_plus_cloud"]

# ─── Gate-dependent variants (need threshold sweep) ────────────────────────────
SWEEP_VARIANTS = ["full_hybrid", "parallel_hybrid", "reactive_cache"]

# ─── Gate thresholds for sweep ──────────────────────────────────────────────────
GATE_THRESHOLDS = [0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.90, 0.92, 0.95]

# ─── Which baselines apply to which datasets ────────────────────────────────────
# local_full and random_3pct don't need cloud, so they work on all datasets.
# But QReCC local_full is very slow (14M passages) — skip it.
# random_3pct only meaningful on NFCorpus (per plan).
BASELINE_DATASET_MAP = {
    "cloud_only":    ["nfcorpus", "scifact", "trec-covid", "qrecc"],
    "local_full":    ["nfcorpus", "scifact", "trec-covid"],  # skip qrecc (too slow)
    "random_3pct":   ["nfcorpus"],  # per plan: NFCorpus only
    "t1_plus_cloud": ["nfcorpus", "scifact", "trec-covid", "qrecc"],
}


def build_baseline_runs(datasets: list, variants: list) -> list:
    """Build list of baseline runs: (dataset, variant, collection, manifest)."""
    runs = []
    for variant in variants:
        if variant not in BASELINE_DATASET_MAP:
            continue
        for ds in BASELINE_DATASET_MAP[variant]:
            if ds not in datasets:
                continue
            ds_cfg = DATASETS[ds]
            runs.append({
                "phase": "baseline",
                "dataset": ds,
                "variant": variant,
                "collection": ds_cfg["collection"],
                "manifest": ds_cfg["manifest"],
                "gate_threshold": None,
                "output_name": f"ablation/baselines/{ds}_{variant}",
                "est_minutes": ds_cfg["est_minutes"],
            })
    return runs


def build_sweep_runs(datasets: list, variants: list, thresholds: list) -> list:
    """Build list of gate sweep runs."""
    runs = []
    for variant in variants:
        for ds in datasets:
            ds_cfg = DATASETS[ds]
            for threshold in thresholds:
                gate_str = f"{threshold:.2f}".replace(".", "")
                runs.append({
                    "phase": "sweep",
                    "dataset": ds,
                    "variant": variant,
                    "collection": ds_cfg["collection"],
                    "manifest": ds_cfg["manifest"],
                    "gate_threshold": threshold,
                    "output_name": f"ablation/sweep/{ds}_{variant}_gate{gate_str}",
                    "est_minutes": ds_cfg["est_minutes"],
                })
    return runs


def run_single_benchmark(run: dict, cluster: dict) -> dict:
    """Execute a single benchmark run on a specific cluster."""
    cmd = [
        PYTHON, "-m", "benchmark.benchmark",
        "--variant", run["variant"],
        "--manifest-file", str(PROJECT / run["manifest"]),
        "--top-k", "5",
        "--collection-name", run["collection"],
        "--output-name", run["output_name"],
    ]
    if run["gate_threshold"] is not None:
        cmd.extend(["--gate-threshold", str(run["gate_threshold"])])

    env = {
        **dict(os.environ),
        "QDRANT_URL": cluster["url"],
        "QDRANT_API_KEY": cluster["key"],
        "QDRANT_COLLECTION": run["collection"],
    }

    start = time.time()
    label = f"{run['dataset']}/{run['variant']}" + (
        f"/g={run['gate_threshold']}" if run["gate_threshold"] else ""
    )
    print(f"[START] {label} on {cluster['name']}")

    try:
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT),
            env=env,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hours max per run
        )
        elapsed = time.time() - start
        status = "PASS" if result.returncode == 0 else "FAIL"
        print(f"[{status}] {label} on {cluster['name']} — {elapsed:.0f}s")

        if result.returncode != 0:
            stderr_snippet = result.stderr[-500:] if result.stderr else "(no stderr)"
            print(f"  STDERR: {stderr_snippet}")

        return {
            **run,
            "cluster": cluster["name"],
            "status": status,
            "elapsed_s": elapsed,
            "returncode": result.returncode,
        }
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        print(f"[TIMEOUT] {label} on {cluster['name']} — {elapsed:.0f}s")
        return {
            **run,
            "cluster": cluster["name"],
            "status": "TIMEOUT",
            "elapsed_s": elapsed,
            "returncode": -1,
        }
    except Exception as e:
        elapsed = time.time() - start
        print(f"[ERROR] {label} on {cluster['name']}: {e}")
        return {
            **run,
            "cluster": cluster["name"],
            "status": "ERROR",
            "elapsed_s": elapsed,
            "returncode": -1,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Comprehensive ablation benchmark suite"
    )
    parser.add_argument(
        "--phase", choices=["all", "baselines", "sweep"],
        default="all",
        help="Which phase to run (default: all)",
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=["nfcorpus", "scifact", "trec-covid", "qrecc"],
        help="Which datasets to run",
    )
    parser.add_argument(
        "--variants", nargs="+",
        default=None,
        help="Which variants to run (default: all for phase)",
    )
    parser.add_argument(
        "--thresholds", nargs="+", type=float,
        default=GATE_THRESHOLDS,
        help="Gate thresholds for sweep (default: 9 values)",
    )
    parser.add_argument(
        "--clusters", type=int, default=6,
        help="Number of clusters to use (1-6)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print plan without running",
    )
    parser.add_argument(
        "--sequential", action="store_true",
        help="Run sequentially instead of in parallel",
    )
    args = parser.parse_args()

    # Build run list
    all_runs = []

    if args.phase in ("all", "baselines"):
        baseline_variants = args.variants if args.variants else BASELINE_VARIANTS
        all_runs.extend(build_baseline_runs(args.datasets, baseline_variants))

    if args.phase in ("all", "sweep"):
        sweep_variants = args.variants if args.variants else SWEEP_VARIANTS
        all_runs.extend(build_sweep_runs(args.datasets, sweep_variants, args.thresholds))

    # Sort by estimated time (fast first for quick feedback)
    all_runs.sort(key=lambda r: r["est_minutes"])

    clusters = CLUSTERS[:args.clusters]
    total_est_hours = sum(r["est_minutes"] for r in all_runs) / 60
    parallel_est_hours = total_est_hours / len(clusters) if clusters else total_est_hours

    # Print plan
    print("=" * 80)
    print("ABLATION BENCHMARK SUITE")
    print("=" * 80)
    print(f"Phase:       {args.phase}")
    print(f"Datasets:    {args.datasets}")
    print(f"Clusters:    {len(clusters)}")
    print(f"Total runs:  {len(all_runs)}")
    print(f"Est. total:  {total_est_hours:.1f}h CPU / {parallel_est_hours:.1f}h wall")
    print()

    # Group by phase
    baseline_runs = [r for r in all_runs if r["phase"] == "baseline"]
    sweep_runs = [r for r in all_runs if r["phase"] == "sweep"]
    print(f"Baselines:   {len(baseline_runs)} runs")
    print(f"Sweep:       {len(sweep_runs)} runs")
    print()

    # Print detailed plan
    for i, run in enumerate(all_runs):
        gate_str = f" gate={run['gate_threshold']}" if run["gate_threshold"] else ""
        print(f"  {i+1:3d}. {run['dataset']:12s} {run['variant']:20s}{gate_str}  "
              f"~{run['est_minutes']}min  → {run['output_name']}")

    if args.dry_run:
        print("\n[DRY RUN] Exiting without running benchmarks.")
        # Save plan
        plan_path = PROJECT / "benchmark" / "results" / "ablation" / "plan.json"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        with open(plan_path, "w") as f:
            json.dump(all_runs, f, indent=2)
        print(f"Plan saved to {plan_path}")
        return

    # Create output directory
    results_dir = PROJECT / "benchmark" / "results" / "ablation"
    results_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("Starting runs...")
    print("=" * 80)

    results = []

    if args.sequential:
        # Sequential execution
        for i, run in enumerate(all_runs):
            cluster = clusters[i % len(clusters)]
            result = run_single_benchmark(run, cluster)
            results.append(result)
    else:
        # Parallel execution across clusters
        # Use ThreadPoolExecutor for true parallelism (subprocess-based I/O).
        # ProcessPoolExecutor + threading.Lock is broken — each process gets
        # its own lock copy, so every worker runs ALL jobs (6× duplication).
        from concurrent.futures import ThreadPoolExecutor

        # Round-robin: assign each run to a cluster, then submit individually
        with ThreadPoolExecutor(max_workers=len(clusters)) as executor:
            futures = {}
            for i, run in enumerate(all_runs):
                cluster = clusters[i % len(clusters)]
                future = executor.submit(run_single_benchmark, run, cluster)
                futures[future] = (run["dataset"], run["variant"], cluster.get("name", cluster.get("id", f"cluster-{i}")))

            for future in as_completed(futures):
                ds, var, cluster_name = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    print(f"[WORKER ERROR] {ds}/{var} on {cluster_name}: {e}")

    # Summary
    print()
    print("=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)

    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] != "PASS")
    total_time = sum(r["elapsed_s"] for r in results)
    wall_time = max(r["elapsed_s"] for r in results) if results else 0

    print(f"Passed:      {passed}/{len(results)}")
    print(f"Failed:      {failed}/{len(results)}")
    print(f"Total CPU:   {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"Wall time:   {wall_time:.0f}s ({wall_time/60:.1f}min)")
    print()

    # Group by dataset
    for ds in sorted(set(r["dataset"] for r in results)):
        ds_results = [r for r in results if r["dataset"] == ds]
        print(f"\n--- {ds.upper()} ---")
        for r in sorted(ds_results, key=lambda x: (x["variant"], x.get("gate_threshold", 0) or 0)):
            gate_str = f"/g={r['gate_threshold']}" if r.get("gate_threshold") else ""
            status = "✓" if r["status"] == "PASS" else "✗"
            print(f"  {status} {r['variant']:20s}{gate_str:8s} on {r['cluster']:20s} — {r['elapsed_s']:.0f}s")

    # Save results manifest
    manifest_path = results_dir / "results_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "total_runs": len(results),
            "passed": passed,
            "failed": failed,
            "results": results,
        }, f, indent=2)
    print(f"\nResults manifest saved to {manifest_path}")

    if failed > 0:
        print(f"\n⚠ {failed} runs failed. Check output directories for details.")

    print("\nDone.")


if __name__ == "__main__":
    main()