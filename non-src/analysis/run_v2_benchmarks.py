#!/usr/bin/env python3
"""
Release-04 V2 Benchmark Runner — Post reactive admission fix.

Runs all system variants with multi-k metrics (nDCG@1,3,5,10 etc).
Uses dual Qdrant clusters for parallel execution.

Usage:
    python scripts/run_v2_benchmarks.py qrecc full_hybrid
    python scripts/run_v2_benchmarks.py qrecc all
    python scripts/run_v2_benchmarks.py beir_nfcorpus all
    python scripts/run_v2_benchmarks.py all all
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent
PYTHON = r"C:\Users\makar\miniconda3\python.exe"

CLUSTER1_URL = os.getenv("QDRANT_URL", "")
CLUSTER1_KEY = os.getenv("QDRANT_API_KEY", "")
CLUSTER2_URL = os.getenv("QDRANT_URL_2", "")
CLUSTER2_KEY = os.getenv("QDRANT_API_KEY_2", "")

# Use quick manifests for QReCC (3.5K queries, ~15 min per variant)
# BEIR manifests are already small (300 queries)
DATASETS = {
    "qrecc": {
        "collection": "hybrid_vdb_qrecc",
        "manifest": "benchmark/workloads/qrecc/session_manifest_quick.jsonl",
        "cluster_url": CLUSTER2_URL,
        "cluster_key": CLUSTER2_KEY,
    },
    "beir_nfcorpus": {
        "collection": "hybrid_vdb_beir_nfcorpus",
        "manifest": "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl",
        "cluster_url": CLUSTER2_URL,
        "cluster_key": CLUSTER2_KEY,
    },
    "beir_scifact": {
        "collection": "hybrid_vdb_beir_scifact",
        "manifest": "benchmark/workloads/beir/scifact/queries_manifest.jsonl",
        "cluster_url": CLUSTER2_URL,
        "cluster_key": CLUSTER2_KEY,
    },
}

ROUTER_VARIANTS = ["full_hybrid", "parallel_hybrid", "reactive_cache"]
BASELINE_VARIANTS = ["cloud_only", "local_full"]
ALL_VARIANTS = ROUTER_VARIANTS + BASELINE_VARIANTS


def run_benchmark(dataset: str, variant: str) -> dict:
    """Run a single benchmark with env overrides for the correct cluster."""
    ds = DATASETS[dataset]
    manifest = str(PROJECT_ROOT / ds["manifest"])

    if not Path(manifest).exists():
        print(f"[ERROR] Manifest not found: {manifest}")
        return {"error": "manifest not found"}

    output_name = f"v2/{dataset}_{variant}"

    env = os.environ.copy()
    env["QDRANT_URL"] = ds["cluster_url"]
    env["QDRANT_API_KEY"] = ds["cluster_key"]
    env["QDRANT_COLLECTION"] = ds["collection"]
    # Keep 500ms interval — cache needs time to fill, avoid double Qdrant reads

    cmd = [
        PYTHON, "-m", "benchmark.benchmark",
        "--variant", variant,
        "--manifest-file", manifest,
        "--top-k", "5",
        "--output-name", output_name,
    ]

    print(f"\n{'='*70}")
    print(f"RUNNING: {dataset} / {variant}")
    print(f"Collection: {ds['collection']}")
    print(f"Cluster: {ds['cluster_url'][:50]}...")
    print(f"Manifest: {manifest}")
    print(f"Output: {output_name}")
    print(f"{'='*70}")

    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env)
    elapsed = time.time() - start

    status = "OK" if result.returncode == 0 else f"FAIL({result.returncode})"
    print(f"\n{status}: {dataset}/{variant} in {elapsed:.1f}s")

    return {"dataset": dataset, "variant": variant, "elapsed": elapsed,
            "exit": result.returncode, "output_name": output_name}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", nargs="?", default="qrecc",
                        choices=list(DATASETS.keys()) + ["all"])
    parser.add_argument("variant", nargs="?", default="full_hybrid",
                        choices=ALL_VARIANTS + ["all", "router_only", "baselines"])
    args = parser.parse_args()

    datasets = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]
    if args.variant == "all":
        variants = ALL_VARIANTS
    elif args.variant == "router_only":
        variants = ROUTER_VARIANTS
    elif args.variant == "baselines":
        variants = BASELINE_VARIANTS
    else:
        variants = [args.variant]

    results = []
    for ds in datasets:
        for var in variants:
            r = run_benchmark(ds, var)
            results.append(r)

    # Save summary
    results_dir = PROJECT_ROOT / "benchmark" / "results" / "v2"
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "run_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()