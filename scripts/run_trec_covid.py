#!/usr/bin/env python3
"""Run benchmark variants on TREC-COVID (BEIR).

WARNING: TREC-COVID has 171K corpus vectors. local_full and random_3pct
fetch ALL vectors from cloud (~30-40 min each). Use --skip-baselines
unless you need the ablation controls.

Usage:
    python scripts/run_trec_covid.py              # all variants
    python scripts/run_trec_covid.py --skip-baselines  # skip slow fetch
    python scripts/run_trec_covid.py --variant cloud_only

Variants: cloud_only, parallel_hybrid, full_hybrid, reactive_cache, local_only, local_full, random_3pct
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
MANIFEST = "benchmark/workloads/beir/trec-covid/queries_manifest.jsonl"
DYNAMIC_DIR = "data/workloads/beir/trec-covid/dynamic"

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
    print(f"  TREC-COVID — {variant}")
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
    parser = argparse.ArgumentParser(description="Run TREC-COVID benchmarks")
    parser.add_argument(
        "--variant", choices=VARIANTS, action="append", default=None,
        help="Variant(s) to run. Omit to run all.",
    )
    parser.add_argument(
        "--skip-baselines", action="store_true",
        help="Skip local_full and random_3pct (very slow cloud fetch on 171K corpus)",
    )
    args = parser.parse_args()

    variants = args.variant or list(VARIANTS)
    if args.skip_baselines:
        variants = [v for v in variants if v not in ("local_full", "random_3pct")]

    results = {}
    for v in variants:
        results[v] = run_variant(v)

    print(f"\n{'='*70}")
    print("SUMMARY — TREC-COVID")
    print(f"{'='*70}")
    for v, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {v:25s} {status}")

    all_ok = all(results.values())
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
