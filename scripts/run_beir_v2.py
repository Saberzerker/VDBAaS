#!/usr/bin/env python3
"""Re-run BEIR benchmarks on Cluster 1 (where the data actually is)."""
import json, os, subprocess, sys, time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

PROJECT = Path(__file__).parent.parent
PYTHON = r"C:\Users\makar\miniconda3\python.exe"
RESULTS_DIR = PROJECT / "benchmark" / "results" / "v2"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

C1_URL = os.getenv("QDRANT_URL", "")
C1_KEY = os.getenv("QDRANT_API_KEY", "")

RUNS = [
    # BEIR NFCorpus — 323 queries, ~3 min each — on Cluster 1
    ("beir_nfcorpus", "cloud_only", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_nfcorpus", "local_full", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_nfcorpus", "full_hybrid", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_nfcorpus", "parallel_hybrid", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_nfcorpus", "reactive_cache", "hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C1_URL, C1_KEY),
    # BEIR SciFact — 300 queries, ~3 min each — on Cluster 1
    ("beir_scifact", "cloud_only", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_scifact", "local_full", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_scifact", "full_hybrid", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_scifact", "parallel_hybrid", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
    ("beir_scifact", "reactive_cache", "hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C1_URL, C1_KEY),
]

def run_one(dataset, variant, collection, manifest, cluster_url, cluster_key):
    output_name = f"v2/{dataset}_{variant}"
    manifest_path = str(PROJECT / manifest)
    env = os.environ.copy()
    env["QDRANT_URL"] = cluster_url
    env["QDRANT_API_KEY"] = cluster_key
    env["QDRANT_COLLECTION"] = collection

    cmd = [PYTHON, "-m", "benchmark.benchmark", "--variant", variant,
           "--manifest-file", manifest_path, "--top-k", "5", "--output-name", output_name]

    print(f"\n{'='*70}\n  RUNNING: {dataset}/{variant}\n  Collection: {collection}\n  Cluster: {cluster_url[:50]}...\n{'='*70}")
    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT), env=env)
    elapsed = time.time() - start
    status = "OK" if result.returncode == 0 else f"FAIL({result.returncode})"
    print(f"\n{status}: {dataset}/{variant} in {elapsed/60:.1f} min")
    return {"dataset": dataset, "variant": variant, "elapsed_sec": elapsed, "exit": result.returncode, "status": status}

if __name__ == "__main__":
    start_from = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    results = []
    for i, (ds, var, coll, manifest, url, key) in enumerate(RUNS):
        if i < start_from:
            continue
        r = run_one(ds, var, coll, manifest, url, key)
        results.append(r)
        with open(RESULTS_DIR / "beir_run_summary.json", "w") as f:
            json.dump(results, f, indent=2, default=str)
    print("\nALL BEIR RUNS COMPLETE")