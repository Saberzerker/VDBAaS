#!/usr/bin/env python3
"""
Run CAsT 2020 benchmarks on cluster 1 (where hybrid_vdb_cast2020 lives).

Variants: cloud_only, local_full, full_hybrid, parallel_hybrid, reactive_cache
"""
import os
import sys
import time
import subprocess
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

PROJECT = Path(__file__).parent.parent
PYTHON = r"C:\Users\makar\miniconda3\python.exe"

C1_URL = os.getenv("QDRANT_URL", "")
C1_KEY = os.getenv("QDRANT_API_KEY", "")

COLLECTION = "hybrid_vdb_cast2020"
MANIFEST = "benchmark/workloads/cast2020/session_manifest_filtered.jsonl"

VARIANTS = ["cloud_only", "local_full", "full_hybrid", "parallel_hybrid", "reactive_cache"]


def run_variant(variant: str) -> int:
    env = os.environ.copy()
    env["QDRANT_URL"] = C1_URL
    env["QDRANT_API_KEY"] = C1_KEY
    env["QDRANT_COLLECTION"] = COLLECTION

    cmd = [
        PYTHON, "-m", "benchmark.benchmark",
        "--variant", variant,
        "--manifest-file", str(PROJECT / MANIFEST),
        "--top-k", "5",
        "--output-name", f"v2/cast2020_{variant}",
    ]

    print(f"\n{'='*70}")
    print(f"  CAsT 2020 / {variant}")
    print(f"  Collection: {COLLECTION}")
    print(f"  Cluster: {C1_URL[:50]}...")
    print(f"  Manifest: {MANIFEST}")
    print(f"{'='*70}\n")

    result = subprocess.run(cmd, cwd=str(PROJECT), env=env)
    return result.returncode


def main():
    print("CAsT 2020 Benchmark Suite")
    print(f"Variants: {VARIANTS}")
    print(f"Collection: {COLLECTION}")
    print()

    results = {}
    for variant in VARIANTS:
        print(f"\n>>> Running {variant}...")
        start = time.time()
        rc = run_variant(variant)
        elapsed = time.time() - start
        results[variant] = (rc, elapsed)
        status = "OK" if rc == 0 else "FAILED"
        print(f"  {variant}: {status} ({elapsed:.1f}s)")

    print("\n" + "=" * 70)
    print("CAsT 2020 BENCHMARK SUMMARY")
    print("=" * 70)
    for variant, (rc, elapsed) in results.items():
        status = "OK" if rc == 0 else "FAILED"
        print(f"  {variant:20s}: {status} ({elapsed:.1f}s)")


if __name__ == "__main__":
    # Allow running specific variants
    if len(sys.argv) > 1:
        VARIANTS = sys.argv[1:]
    main()