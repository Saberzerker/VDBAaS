#!/usr/bin/env python3
"""
Seed all 6 Qdrant clusters with the 3 benchmark collections.

Collections:
  - hybrid_vdb_qrecc          (QReCC corpus)
  - hybrid_vdb_beir_nfcorpus   (NFCorpus)
  - hybrid_vdb_beir_scifact    (SciFact)

Usage:
    python scripts/seed_all_clusters.py [--skip-existing]

This runs seeding in parallel across clusters (6 workers) but sequentially
per cluster (3 collections each). Estimated time: ~30-60 min per cluster
depending on corpus size and network speed.
"""

import subprocess
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

PROJECT = Path(__file__).parent.parent
PYTHON = r"C:\Users\makar\miniconda3\python.exe"

# ─── Cluster definitions (same as run_suite_parallel.py) ────────────────────────
CLUSTERS = [
    {
        "name": "Saberzerker",
        "url": "https://6745991f-e95e-4e07-8dfe-87acb7305012.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZmMwZTc4NTEtZmUxYi00NGU5LWJhZjQtNTYwZWM0M2Q3MWQ0In0.FcldBhadRIChav4kskFGJYUaMOHlSJInTYJ6e_nfwms",
    },
    {
        "name": "makarand0211",
        "url": "https://c31bd572-4233-4447-a0f8-bf2b2b879258.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6Y2NkNzkzNzItNTEwYy00ZGQ5LWI4OGItOTZjMzE3OTkyOTczIn0.V2iQIGEAouaW-Z5sg8pCO0vl2bBMvgxv_VDMWWAA0es",
    },
    {
        "name": "6091mak",
        "url": "https://6a98c5fa-388d-4807-b967-a7db97f9e31e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ODhiMmU2NzQtOWJhMy00NTQ5LWI5NjgtNzZiZTQzN2YyNDY5In0.NXuumo13SuEEoo_ISZ61PtHBDZL6lJcT6OWYvGSPi2c",
    },
    {
        "name": "PES1202201299",
        "url": "https://4ecdc2ff-ba3a-46cf-b8a4-59efcb589ab3.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NTdmYWE4YTgtMDFkYy00NWNmLWEwOTQtMTA1ZjI3MDM3ZGVjIn0.44ZpuKeF7Fw63zmWVfMilYl2j1kJDNA3GHHgZC17Tg8",
    },
    {
        "name": "roithisyear",
        "url": "https://191f45e7-f706-416d-b0b6-d7cd1ac88ecb.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZDZjNjUxYjMtNGVjOC00ZGQzLTg1ZjUtYWIxZDRhZjIyMGMwIn0.XaUb6nsacv9HBLvDhzzYN7XFhWfO5aMBx7De8p9p4lc",
    },
    {
        "name": "spammak",
        "url": "https://f1343199-5b6d-4d58-bd0e-64e6ca2aa76e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
        "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NjdjZDJiNjYtY2Q0Mi00YzQ4LTkyYjQtMjU2YzhjZTU0MWY2In0.kZ7OPMDkZofAYYlQgXlhUbH95FySZ_46Ey8h0LdnURc",
    },
]

# ─── Collections to seed ─────────────────────────────────────────────────────────
# Each tuple: (collection_name, workload_dir)
SEED_TASKS = [
    ("hybrid_vdb_qrecc", "benchmark/workloads/qrecc"),
    ("hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus"),
    ("hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact"),
    ("hybrid_vdb_beir_trec-covid", "benchmark/workloads/beir/trec-covid"),
]


def seed_collection(cluster: dict, collection_name: str, workload_dir: str,
                    skip_existing: bool = True) -> dict:
    """Seed one collection on one cluster using seed_cloud.py."""
    cmd = [
        PYTHON, str(PROJECT / "scripts" / "seed_cloud.py"),
        "--workload-dir", str(PROJECT / workload_dir),
        "--collection-name", collection_name,
        "--yes",
        "--batch-size", "200",
    ]
    if skip_existing:
        cmd.append("--skip-existing")

    env = {
        **dict(__import__("os").environ),
        "QDRANT_URL": cluster["url"],
        "QDRANT_API_KEY": cluster["key"],
        "QDRANT_COLLECTION": collection_name,
    }

    start = time.time()
    label = f"{cluster['name']}/{collection_name}"
    print(f"[SEED START] {label}")

    result = subprocess.run(
        cmd,
        cwd=str(PROJECT),
        env=env,
        capture_output=True,
        text=True,
        timeout=7200,  # 2 hours max per seed
    )
    elapsed = time.time() - start

    status = "PASS" if result.returncode == 0 else "FAIL"
    print(f"[SEED {status}] {label} — {elapsed:.0f}s")

    if result.returncode != 0:
        stderr_snippet = result.stderr[-500:] if result.stderr else "(no stderr)"
        print(f"  Error: {stderr_snippet}")

    return {
        "cluster": cluster["name"],
        "collection": collection_name,
        "status": status,
        "elapsed_s": elapsed,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Seed all 6 clusters with benchmark collections")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="Skip vectors that already exist (resume mode)")
    parser.add_argument("--no-skip-existing", action="store_true",
                        help="Re-upload all vectors (overwrite)")
    parser.add_argument("--clusters", type=int, default=6,
                        help="Number of clusters to seed (1-6)")
    parser.add_argument("--collections", nargs="+",
                        default=["qrecc", "nfcorpus", "scifact", "trec-covid"],
                        help="Which collections to seed")
    args = parser.parse_args()

    skip_existing = not args.no_skip_existing
    clusters = CLUSTERS[:args.clusters]

    # Filter collections
    collection_map = {
        "qrecc": ("hybrid_vdb_qrecc", "benchmark/workloads/qrecc"),
        "nfcorpus": ("hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus"),
        "scifact": ("hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact"),
        "trec-covid": ("hybrid_vdb_beir_trec-covid", "benchmark/workloads/beir/trec-covid"),
    }
    tasks = [
        (coll_name, workload_dir)
        for short_name, (coll_name, workload_dir) in collection_map.items()
        if short_name in args.collections
    ]

    total_seeds = len(clusters) * len(tasks)

    print("=" * 70)
    print("SEED ALL CLUSTERS")
    print("=" * 70)
    print(f"Clusters:     {len(clusters)}")
    print(f"Collections:  {len(tasks)}")
    print(f"Total seeds:  {total_seeds}")
    print(f"Skip existing: {skip_existing}")
    print()

    for cluster in clusters:
        print(f"  {cluster['name']}:")
        for coll_name, workload_dir in tasks:
            print(f"    - {coll_name}")

    print()
    print("Starting parallel seeding (6 clusters in parallel, 3 collections each)...")
    print("=" * 70)

    results = []
    # Run all clusters in parallel, but collections sequentially per cluster
    with ProcessPoolExecutor(max_workers=len(clusters)) as executor:
        futures = {}
        for cluster in clusters:
            for coll_name, workload_dir in tasks:
                future = executor.submit(
                    seed_collection, cluster, coll_name, workload_dir, skip_existing
                )
                futures[future] = (cluster["name"], coll_name)

        for future in as_completed(futures):
            cluster_name, coll_name = futures[future]
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                print(f"[SEED ERROR] {cluster_name}/{coll_name}: {e}")
                results.append({
                    "cluster": cluster_name,
                    "collection": coll_name,
                    "status": "ERROR",
                    "elapsed_s": 0,
                })

    # Summary
    print()
    print("=" * 70)
    print("SEED SUMMARY")
    print("=" * 70)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] != "PASS")

    print(f"Seeded:  {passed}/{len(results)}")
    print(f"Failed:  {failed}/{len(results)}")
    print()

    for r in sorted(results, key=lambda x: (x["cluster"], x["collection"])):
        status = "OK" if r["status"] == "PASS" else "FAIL"
        print(f"  {status} {r['cluster']:20s} / {r['collection']:35s} — {r['elapsed_s']:.0f}s")

    if failed > 0:
        print(f"\n⚠ {failed} seeds failed. Re-run with --skip-existing to resume.")

    print("\nDone. Ready to run benchmarks with: python scripts/run_suite_parallel.py")


if __name__ == "__main__":
    main()