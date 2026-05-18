#!/usr/bin/env python3
"""
Parallel benchmark suite — runs all 9 combinations (3 datasets × 3 variants)
across 6 Qdrant clusters simultaneously.

Usage:
    python scripts/run_suite_parallel.py

Each cluster gets one benchmark at a time. When a cluster finishes, it picks
up the next pending run. Total wall time ≈ longest single run (~30-45 min)
instead of 9 × 30min = 4.5 hours sequential.

Prerequisites:
    - 6 Qdrant clusters seeded with the appropriate collections
    - Seed first: python scripts/seed_all_clusters.py
"""

import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT = Path(__file__).parent.parent
PYTHON = r"C:\Users\makar\miniconda3\python.exe"

# ─── Cluster definitions ───────────────────────────────────────────────────────
# 6 fresh clusters in australia-southeast1
CLUSTERS = [
    {
        "id": "cluster-1", "name": "c1",
        "url": "https://6745991f-e95e-4e07-8dfe-87acb7305012.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZmMwZTc4NTEtZmUxYi00NGU5LWJhZjQtNTYwZWM0M2Q3MWQ0In0.FcldBhadRIChav4kskFGJYUaMOHlSJInTYJ6e_nfwms",
    },
    {
        "id": "cluster-2", "name": "c2",
        "url": "https://c31bd572-4233-4447-a0f8-bf2b2b879258.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6Y2NkNzkzNzItNTEwYy00ZGQ5LWI4OGItOTZjMzE3OTkyOTczIn0.V2iQIGEAouaW-Z5sg8pCO0vl2bBMvgxv_VDMWWAA0es",
    },
    {
        "id": "cluster-3", "name": "c3",
        "url": "https://6a98c5fa-388d-4807-b967-a7db97f9e31e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ODhiMmU2NzQtOWJhMy00NTQ5LWI5NjgtNzZiZTQzN2YyNDY5In0.NXuumo13SuEEoo_ISZ61PtHBDZL6lJcT6OWYvGSPi2c",
    },
    {
        "id": "cluster-4", "name": "c4",
        "url": "https://4ecdc2ff-ba3a-46cf-b8a4-59efcb589ab3.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NTdmYWE4YTgtMDFkYy00NWNmLWEwOTQtMTA1ZjI3MDM3ZGVjIn0.44ZpuKeF7Fw63zmWVfMilYl2j1kJDNA3GHHgZC17Tg8",
    },
    {
        "id": "cluster-5", "name": "c5",
        "url": "https://191f45e7-f706-416d-b0b6-d7cd1ac88ecb.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZDZjNjUxYjMtNGVjOC00ZGQzLTg1ZjUtYWIxZDRhZjIyMGMwIn0.XaUb6nsacv9HBLvDhzzYN7XFhWfO5aMBx7De8p9p4lc",
    },
    {
        "id": "cluster-6", "name": "c6",
        "url": "https://f1343199-5b6d-4d58-bd0e-64e6ca2aa76e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NjdjZDJiNjYtY2Q0Mi00YzQ4LTkyYjQtMjU2YzhjZTU0MWY2In0.kZ7OPMDkZofAYYlQgXlhUbH95FySZ_46Ey8h0LdnURc",
    },
]

# ─── Benchmark definitions ──────────────────────────────────────────────────────
# Each run: (dataset, variant, collection_name, manifest_file)
# Collection names must match what's seeded in Qdrant cloud.

BENCHMARKS = [
    # QReCC — 5 variants (each on its own cluster)
    ("qrecc", "cloud_only",      "hybrid_vdb_qrecc",          "benchmark/workloads/qrecc/session_manifest_quick.jsonl"),
    ("qrecc", "true_lru",        "hybrid_vdb_qrecc",          "benchmark/workloads/qrecc/session_manifest_quick.jsonl"),
    ("qrecc", "reactive_cache",  "hybrid_vdb_qrecc",          "benchmark/workloads/qrecc/session_manifest_quick.jsonl"),
    ("qrecc", "full_hybrid",     "hybrid_vdb_qrecc",          "benchmark/workloads/qrecc/session_manifest_quick.jsonl"),
    ("qrecc", "parallel_hybrid", "hybrid_vdb_qrecc",          "benchmark/workloads/qrecc/session_manifest_quick.jsonl"),
    # BEIR NFCorpus — 5 variants
    ("beir_nfcorpus", "cloud_only",      "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl"),
    ("beir_nfcorpus", "true_lru",        "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl"),
    ("beir_nfcorpus", "reactive_cache",  "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl"),
    ("beir_nfcorpus", "full_hybrid",     "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl"),
    ("beir_nfcorpus", "parallel_hybrid", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl"),
    # BEIR SciFact — 5 variants
    ("beir_scifact", "cloud_only",      "hybrid_vdb_beir_scifact",   "benchmark/workloads/beir/scifact/queries_manifest.jsonl"),
    ("beir_scifact", "true_lru",        "hybrid_vdb_beir_scifact",   "benchmark/workloads/beir/scifact/queries_manifest.jsonl"),
    ("beir_scifact", "reactive_cache",  "hybrid_vdb_beir_scifact",   "benchmark/workloads/beir/scifact/queries_manifest.jsonl"),
    ("beir_scifact", "full_hybrid",     "hybrid_vdb_beir_scifact",   "benchmark/workloads/beir/scifact/queries_manifest.jsonl"),
    ("beir_scifact", "parallel_hybrid", "hybrid_vdb_beir_scifact",   "benchmark/workloads/beir/scifact/queries_manifest.jsonl"),
]


def run_benchmark(cluster_idx: int, cluster: dict, dataset: str, variant: str,
                  collection: str, manifest: str) -> dict:
    """Run a single benchmark on a specific cluster."""
    output_name = f"validation/{dataset}_{variant}"
    # Per parallel-safety fix: each variant gets its own isolated dynamic/ dir.
    workload_dir = str((PROJECT / manifest).parent.parent)
    dynamic_override = f"{workload_dir}/dynamic_{variant}"
    cmd = [
        PYTHON, "-m", "benchmark.benchmark",
        "--variant", variant,
        "--manifest-file", str(PROJECT / manifest),
        "--top-k", "5",
        "--collection-name", collection,
        "--output-name", output_name,
        "--dynamic-dir-override", dynamic_override,
    ]
    # cold-start for Tier 2 variants only
    if variant in ("reactive_cache", "full_hybrid", "parallel_hybrid", "true_lru"):
        cmd.append("--cold-start")
    env = {
        **dict(__import__("os").environ),
        "QDRANT_URL": cluster["url"],
        "QDRANT_API_KEY": cluster["key"],
        "QDRANT_COLLECTION": collection,
    }

    start = time.time()
    label = f"{dataset}/{variant} on {cluster['id']}"
    print(f"[START] {label}")

    result = subprocess.run(
        cmd,
        cwd=str(PROJECT),
        env=env,
        capture_output=True,
        text=True,
        timeout=3600,  # 1 hour max per run
    )
    elapsed = time.time() - start

    status = "PASS" if result.returncode == 0 else "FAIL"
    print(f"[{status}] {label} — {elapsed:.0f}s")

    if result.returncode != 0:
        print(f"  STDERR: {result.stderr[-500:]}" if result.stderr else "  (no stderr)")

    return {
        "dataset": dataset,
        "variant": variant,
        "cluster": cluster["id"],
        "status": status,
        "elapsed_s": elapsed,
        "returncode": result.returncode,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Parallel benchmark suite across 6 clusters")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without running")
    parser.add_argument("--datasets", nargs="+", default=["qrecc", "beir_nfcorpus", "beir_scifact"],
                        help="Which datasets to run (default: all)")
    parser.add_argument("--variants", nargs="+", default=["cloud_only", "true_lru", "reactive_cache", "full_hybrid", "parallel_hybrid"],
                        help="Which variants to run (default: all 5)")
    args = parser.parse_args()

    # Filter benchmarks
    runs = [
        (ds, var, coll, manifest)
        for ds, var, coll, manifest in BENCHMARKS
        if ds in args.datasets and var in args.variants
    ]

    print("=" * 70)
    print("PARALLEL BENCHMARK SUITE — Proactive Prefetch V5")
    print("=" * 70)
    print(f"Clusters:  {len(CLUSTERS)}")
    print(f"Runs:      {len(runs)}")
    print(f"Datasets:  {args.datasets}")
    print(f"Variants:  {args.variants}")
    print()

    for i, (ds, var, coll, manifest) in enumerate(runs):
        cluster = CLUSTERS[i % len(CLUSTERS)]
        print(f"  {i+1}. {ds}/{var} → {cluster['name']} ({coll})")

    if args.dry_run:
        print("\n[DRY RUN] Exiting without running benchmarks.")
        return

    print()
    print("Starting parallel runs...")
    print("=" * 70)

    results = []
    with ProcessPoolExecutor(max_workers=len(CLUSTERS)) as executor:
        futures = {}
        for i, (ds, var, coll, manifest) in enumerate(runs):
            cluster = CLUSTERS[i % len(CLUSTERS)]
            future = executor.submit(
                run_benchmark, i % len(CLUSTERS), cluster, ds, var, coll, manifest
            )
            futures[future] = (ds, var, cluster["name"])

        for future in as_completed(futures):
            ds, var, cluster_name = futures[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                print(f"[ERROR] {ds}/{var} on {cluster_name}: {e}")
                results.append({
                    "dataset": ds,
                    "variant": var,
                    "cluster": cluster_name,
                    "status": "ERROR",
                    "elapsed_s": 0,
                    "returncode": -1,
                })

    # Summary
    print()
    print("=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] != "PASS")
    total_time = sum(r["elapsed_s"] for r in results)
    wall_time = max(r["elapsed_s"] for r in results) if results else 0

    print(f"Passed:  {passed}/{len(results)}")
    print(f"Failed:  {failed}/{len(results)}")
    print(f"Total CPU time: {total_time:.0f}s ({total_time/60:.1f}min)")
    print(f"Wall time:      {wall_time:.0f}s ({wall_time/60:.1f}min)")
    print()

    for r in sorted(results, key=lambda x: (x["dataset"], x["variant"])):
        status = "✓" if r["status"] == "PASS" else "✗"
        print(f"  {status} {r['dataset']}/{r['variant']:20s} on {r['cluster']:20s} — {r['elapsed_s']:.0f}s")

    if failed > 0:
        print(f"\n⚠ {failed} runs failed. Check output directories for details.")

    print("\nDone.")


if __name__ == "__main__":
    main()