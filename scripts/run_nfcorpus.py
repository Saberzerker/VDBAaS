#!/usr/bin/env python3
"""Run all benchmark variants on NFCorpus (BEIR).

Usage:
    python scripts/run_nfcorpus.py              # all variants
    python scripts/run_nfcorpus.py --variant cloud_only  # single variant

Variants: cloud_only, parallel_hybrid, full_hybrid, reactive_cache, local_only, local_full, random_3pct
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
MANIFEST = "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl"
DYNAMIC_DIR = "data/workloads/beir/nfcorpus/dynamic"

VARIANTS = [
    "cloud_only",
    "parallel_hybrid",
    "full_hybrid",
    "reactive_cache",
    "t1_plus_cloud",
    "local_only",
    "local_full",
    "random_3pct",
]


def run_variant(variant: str) -> bool:
    """Run a single benchmark variant. Returns True on success."""
    # Clean dynamic/ before each run to prevent T2 state contamination
    dyn = PROJECT_ROOT / DYNAMIC_DIR
    if dyn.exists():
        shutil.rmtree(dyn)

    cmd = [
        sys.executable,
        "benchmark/benchmark.py",
        "--manifest-file", MANIFEST,
        "--mode", "full",
        "--variant", variant,
        "--top-k", "5",
    ]

    print(f"\n{'='*70}")
    print(f"  NFCorpus — {variant}")
    print(f"{'='*70}")

    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"  FAILED ({variant}) after {elapsed:.0f}s — exit code {result.returncode}")
        return False

    print(f"  OK ({variant}) — {elapsed:.0f}s")
    return True


def main():
    parser = argparse.ArgumentParser(description="Run NFCorpus benchmarks")
    parser.add_argument(
        "--variant", choices=VARIANTS, action="append", default=None,
        help="Variant(s) to run. Omit to run all.",
    )
    parser.add_argument(
        "--skip-baselines", action="store_true",
        help="Skip local_full and random_3pct (slow cloud fetch)",
    )
    args = parser.parse_args()

    variants = args.variant or list(VARIANTS)
    if args.skip_baselines:
        variants = [v for v in variants if v not in ("local_full", "random_3pct")]

    results = {}
    for v in variants:
        results[v] = run_variant(v)

    print(f"\n{'='*70}")
    print("SUMMARY — NFCorpus")
    print(f"{'='*70}")
    for v, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {v:25s} {status}")

    all_ok = all(results.values())
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
