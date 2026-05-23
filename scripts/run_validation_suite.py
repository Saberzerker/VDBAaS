#!/usr/bin/env python3
"""
4×4 Validation Benchmark Suite

Runs 4 variants × 4 datasets to validate current code status:
  Variants:  cloud_only, true_lru, reactive_cache, full_hybrid
  Datasets:  nfcorpus, scifact, trec-covid, qrecc

Uses 6 Qdrant clusters in parallel.

Usage:
    python scripts/run_validation_suite.py
    python scripts/run_validation_suite.py --dry-run
    python scripts/run_validation_suite.py --datasets nfcorpus scifact
    python scripts/run_validation_suite.py --sequential
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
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
DATASETS = {
    "nfcorpus": {
        "collection": "hybrid_vdb_beir_nfcorpus",
        "manifest": "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl",
        "est_minutes": 3,
    },
    "scifact": {
        "collection": "hybrid_vdb_beir_scifact",
        "manifest": "benchmark/workloads/beir/scifact/queries_manifest.jsonl",
        "est_minutes": 3,
    },
    "trec-covid": {
        "collection": "hybrid_vdb_beir_trec-covid",
        "manifest": "benchmark/workloads/beir/trec-covid/queries_manifest.jsonl",
        "est_minutes": 30,
    },
    "qrecc": {
        "collection": "hybrid_vdb_qrecc",
        "manifest": "benchmark/workloads/qrecc/session_manifest_quick.jsonl",
        "est_minutes": 30,
    },
}

# ─── Validation variants ────────────────────────────────────────────────────────
VARIANTS = ["cloud_only", "true_lru", "reactive_cache", "full_hybrid"]


def build_runs(datasets: list, variants: list) -> list:
    """Build list of all runs: 4 variants × 4 datasets = 16 runs."""
    runs = []
    for variant in variants:
        for ds in datasets:
            ds_cfg = DATASETS[ds]
            runs.append({
                "dataset": ds,
                "variant": variant,
                "collection": ds_cfg["collection"],
                "manifest": ds_cfg["manifest"],
                "output_name": f"validation/{ds}_{variant}",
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

    env = {
        **dict(os.environ),
        "QDRANT_URL": cluster["url"],
        "QDRANT_API_KEY": cluster["key"],
        "QDRANT_COLLECTION": run["collection"],
    }

    start = time.time()
    label = f"{run['dataset']}/{run['variant']}"
    print(f"[START] {label} on {cluster['name']}")

    try:
        result = subprocess.run(
            cmd,
            cwd=str(PROJECT),
            env=env,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hours max
        )
        elapsed = time.time() - start
        status = "PASS" if result.returncode == 0 else "FAIL"
        print(f"[{status}] {label} on {cluster['name']} — {elapsed:.0f}s")

        if result.returncode != 0:
            stderr_snippet = result.stderr[-800:] if result.stderr else "(no stderr)"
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
        return {**run, "cluster": cluster["name"], "status": "TIMEOUT", "elapsed_s": elapsed, "returncode": -1}
    except Exception as e:
        elapsed = time.time() - start
        print(f"[ERROR] {label} on {cluster['name']}: {e}")
        return {**run, "cluster": cluster["name"], "status": "ERROR", "elapsed_s": elapsed, "returncode": -1}


def main():
    parser = argparse.ArgumentParser(description="4×4 Validation Benchmark Suite")
    parser.add_argument("--datasets", nargs="+",
                        default=["nfcorpus", "scifact", "trec-covid", "qrecc"],
                        help="Which datasets to run")
    parser.add_argument("--variants", nargs="+",
                        default=VARIANTS,
                        help="Which variants to run")
    parser.add_argument("--clusters", type=int, default=6,
                        help="Number of clusters to use (1-6)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan without running")
    parser.add_argument("--sequential", action="store_true",
                        help="Run sequentially instead of in parallel")
    args = parser.parse_args()

    runs = build_runs(args.datasets, args.variants)
    clusters = CLUSTERS[:args.clusters]

    # Sort: fast runs first for quick feedback
    runs.sort(key=lambda r: r["est_minutes"])

    total_est = sum(r["est_minutes"] for r in runs)
    parallel_est = total_est / len(clusters) if clusters else total_est

    print("=" * 80)
    print("4×4 VALIDATION BENCHMARK SUITE")
    print("=" * 80)
    print(f"Variants:    {args.variants}")
    print(f"Datasets:    {args.datasets}")
    print(f"Total runs:  {len(runs)}")
    print(f"Clusters:    {len(clusters)}")
    print(f"Est. total:  {total_est}min CPU / {parallel_est:.0f}min wall")
    print()

    for i, run in enumerate(runs):
        print(f"  {i+1:2d}. {run['dataset']:12s} {run['variant']:20s}  "
              f"~{run['est_minutes']}min  -> {run['output_name']}")

    if args.dry_run:
        print("\n[DRY RUN] Exiting without running benchmarks.")
        plan_path = PROJECT / "benchmark" / "results" / "validation" / "plan.json"
        plan_path.parent.mkdir(parents=True, exist_ok=True)
        with open(plan_path, "w") as f:
            json.dump(runs, f, indent=2)
        print(f"Plan saved to {plan_path}")
        return

    # Create output directory
    results_dir = PROJECT / "benchmark" / "results" / "validation"
    results_dir.mkdir(parents=True, exist_ok=True)

    print()
    print("Starting runs...")
    print("=" * 80)

    results = []

    if args.sequential:
        for i, run in enumerate(runs):
            cluster = clusters[i % len(clusters)]
            result = run_single_benchmark(run, cluster)
            results.append(result)
    else:
        # Parallel: launch each run as a separate subprocess
        # Round-robin assign runs to clusters
        procs = []
        for i, run in enumerate(runs):
            cluster = clusters[i % len(clusters)]
            cmd = [
                PYTHON, "-m", "benchmark.benchmark",
                "--variant", run["variant"],
                "--manifest-file", str(PROJECT / run["manifest"]),
                "--top-k", "5",
                "--collection-name", run["collection"],
                "--output-name", run["output_name"],
            ]
            env = {
                **dict(os.environ),
                "QDRANT_URL": cluster["url"],
                "QDRANT_API_KEY": cluster["key"],
                "QDRANT_COLLECTION": run["collection"],
            }
            label = f"{run['dataset']}/{run['variant']}"
            print(f"[START] {label} on {cluster['name']}")
            p = subprocess.Popen(cmd, cwd=str(PROJECT), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            procs.append((p, run, cluster))

        # Wait for all and collect results
        for p, run, cluster in procs:
            stdout, stderr = p.communicate(timeout=7200)
            elapsed = 0
            status = "PASS" if p.returncode == 0 else "FAIL"
            label = f"{run['dataset']}/{run['variant']}"
            print(f"[{status}] {label} on {cluster['name']}")
            if p.returncode != 0 and stderr:
                print(f"  STDERR: {stderr[-500:].decode('utf-8', errors='replace')}")
            results.append({
                **run,
                "cluster": cluster["name"],
                "status": status,
                "elapsed_s": elapsed,
                "returncode": p.returncode,
            })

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

    # Per-dataset summary
    for ds in sorted(set(r["dataset"] for r in results)):
        ds_results = [r for r in results if r["dataset"] == ds]
        print(f"\n--- {ds.upper()} ---")
        for r in sorted(ds_results, key=lambda x: x["variant"]):
            status = "✓" if r["status"] == "PASS" else "✗"
            print(f"  {status} {r['variant']:20s} on {r['cluster']:20s} — {r['elapsed_s']:.0f}s")

    # Save manifest
    manifest_path = results_dir / "results_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "total_runs": len(results),
            "passed": passed,
            "failed": failed,
            "results": results,
        }, f, indent=2)
    print(f"\nManifest saved to {manifest_path}")

    if failed > 0:
        print(f"\n⚠ {failed} runs failed.")

    print("\nDone.")


if __name__ == "__main__":
    main()