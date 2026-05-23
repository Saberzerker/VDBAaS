#!/usr/bin/env python3
"""
Run ALL V2 benchmarks sequentially. Each run uses the correct cluster via env overrides.
QReCC uses cluster 2, BEIR uses cluster 2 (same cluster, sequential so no conflicts).

Estimated total: ~3 hours (QReCC: 5×29min, BEIR: 10×3min)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

PROJECT = Path(__file__).parent.parent
PYTHON = r"C:\Users\makar\miniconda3\python.exe"
RESULTS_DIR = PROJECT / "benchmark" / "results" / "v2"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

C1_URL = os.getenv("QDRANT_URL", "")
C1_KEY = os.getenv("QDRANT_API_KEY", "")
C2_URL = os.getenv("QDRANT_URL_2", "")
C2_KEY = os.getenv("QDRANT_API_KEY_2", "")

# All runs in order: QReCC first (most important), then BEIR
RUNS = [
    # QReCC — 3.5K queries, ~29 min each — on Cluster 2
    ("qrecc", "full_hybrid", "hybrid_vdb_qrecc", "benchmark/workloads/qrecc/session_manifest_quick.jsonl", C2_URL, C2_KEY),
    ("qrecc", "parallel_hybrid", "hybrid_vdb_qrecc", "benchmark/workloads/qrecc/session_manifest_quick.jsonl", C2_URL, C2_KEY),
    ("qrecc", "reactive_cache", "hybrid_vdb_qrecc", "benchmark/workloads/qrecc/session_manifest_quick.jsonl", C2_URL, C2_KEY),
    ("qrecc", "cloud_only", "hybrid_vdb_qrecc", "benchmark/workloads/qrecc/session_manifest_quick.jsonl", C2_URL, C2_KEY),
    ("qrecc", "local_full", "hybrid_vdb_qrecc", "benchmark/workloads/qrecc/session_manifest_quick.jsonl", C2_URL, C2_KEY),
    # BEIR NFCorpus — 323 queries, ~3 min each — on Cluster 1 (data is there)
    ("beir_nfcorpus", "full_hybrid", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_nfcorpus", "parallel_hybrid", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_nfcorpus", "reactive_cache", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_nfcorpus", "cloud_only", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_nfcorpus", "local_full", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    # BEIR SciFact — 300 queries, ~3 min each — on Cluster 1
    ("beir_scifact", "full_hybrid", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_scifact", "parallel_hybrid", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_scifact", "reactive_cache", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_scifact", "cloud_only", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_scifact", "local_full", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
]


def run_one(dataset, variant, collection, manifest, cluster_url, cluster_key):
    output_name = f"v2/{dataset}_{variant}"
    manifest_path = str(PROJECT / manifest)

    env = os.environ.copy()
    env["QDRANT_URL"] = cluster_url
    env["QDRANT_API_KEY"] = cluster_key
    env["QDRANT_COLLECTION"] = collection

    cmd = [
        PYTHON, "-m", "benchmark.benchmark",
        "--variant", variant,
        "--manifest-file", manifest_path,
        "--top-k", "5",
        "--output-name", output_name,
    ]

    print(f"\n{'='*70}")
    print(f"  RUNNING: {dataset} / {variant}")
    print(f"  Collection: {collection}")
    print(f"  Cluster: {cluster_url[:50]}...")
    print(f"  Output: {output_name}")
    print(f"{'='*70}\n")

    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT), env=env)
    elapsed = time.time() - start

    status = "OK" if result.returncode == 0 else f"FAIL({result.returncode})"
    print(f"\n{status}: {dataset}/{variant} in {elapsed/60:.1f} min\n")

    return {"dataset": dataset, "variant": variant, "elapsed_sec": elapsed,
            "exit": result.returncode, "output_name": output_name, "status": status}


def main():
    # Allow resuming from a specific run index
    start_from = int(sys.argv[1]) if len(sys.argv) > 1 else 0

    results = []
    for i, (ds, var, coll, manifest, url, key) in enumerate(RUNS):
        if i < start_from:
            print(f"SKIPPING run {i}: {ds}/{var} (resuming from {start_from})")
            continue
        r = run_one(ds, var, coll, manifest, url, key)
        results.append(r)

        # Save progress after each run
        with open(RESULTS_DIR / "run_summary.json", "w") as f:
            json.dump(results, f, indent=2, default=str)

    print(f"\n{'='*70}")
    print("ALL RUNS COMPLETE")
    print(f"{'='*70}")
    for r in results:
        print(f"  {r['dataset']}/{r['variant']}: {r['status']} ({r['elapsed_sec']/60:.1f} min)")


if __name__ == "__main__":
    main()