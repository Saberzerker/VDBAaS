#!/usr/bin/env python3
"""
Launch a single benchmark run with proper env var overrides.
Runs in foreground — call from run_all_v2.py which chains runs sequentially.
"""
import os
import sys
import subprocess
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

PROJECT = Path(__file__).parent.parent
PYTHON = r"C:\Users\makar\miniconda3\python.exe"

def run(dataset, variant, manifest, collection, cluster_url, cluster_key, output_name):
    env = os.environ.copy()
    env["QDRANT_URL"] = cluster_url
    env["QDRANT_API_KEY"] = cluster_key
    env["QDRANT_COLLECTION"] = collection

    cmd = [
        PYTHON, "-m", "benchmark.benchmark",
        "--variant", variant,
        "--manifest-file", str(PROJECT / manifest),
        "--top-k", "5",
        "--output-name", output_name,
    ]

    print(f"\n{'='*70}")
    print(f"  {dataset} / {variant}")
    print(f"  Collection: {collection}")
    print(f"  Cluster: {cluster_url[:50]}...")
    print(f"  Output: {output_name}")
    print(f"{'='*70}\n")

    result = subprocess.run(cmd, cwd=str(PROJECT), env=env)
    return result.returncode

if __name__ == "__main__":
    ds, var = sys.argv[1], sys.argv[2]
    
    C1_URL = os.getenv("QDRANT_URL", "")
    C1_KEY = os.getenv("QDRANT_API_KEY", "")
    C2_URL = os.getenv("QDRANT_URL_2", "")
    C2_KEY = os.getenv("QDRANT_API_KEY_2", "")

    CONFIGS = {
        "qrecc": ("hybrid_vdb_qrecc", "benchmark/workloads/qrecc/session_manifest_quick.jsonl", C2_URL, C2_KEY),
        "beir_nfcorpus": ("hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl", C2_URL, C2_KEY),
        "beir_scifact": ("hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl", C2_URL, C2_KEY),
    }

    coll, manifest, url, key = CONFIGS[ds]
    rc = run(ds, var, manifest, coll, url, key, f"v2/{ds}_{var}")
    sys.exit(rc)