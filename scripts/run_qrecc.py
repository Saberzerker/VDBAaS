#!/usr/bin/env python3
"""Run benchmark variants on QReCC (session-ordered conversational retrieval).

QReCC is the primary dataset for evaluating the anchor-and-momentum system.
Use --quick for the 500-conversation manifest (~30 min per variant).
Use --full for the 14K-conversation manifest (~6-9 hours per variant).

Usage:
    python scripts/run_qrecc.py --quick                     # quick, all variants
    python scripts/run_qrecc.py --quick --variant cloud_only # quick, single variant
    python scripts/run_qrecc.py --full                      # full 14K conversations

Variants: cloud_only, parallel_hybrid, full_hybrid, reactive_cache, local_only
Note: local_full and random_3pct are NOT session-ordered and not meaningful for QReCC.
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
MANIFEST_QUICK = "benchmark/workloads/qrecc/session_manifest_quick.jsonl"
MANIFEST_FULL = "benchmark/workloads/qrecc/session_manifest.jsonl"
DYNAMIC_DIR = "data/workloads/qrecc/dynamic"

# QReCC: session-ordered variants only. Baselines not meaningful for conversational eval.
VARIANTS = [
    "cloud_only",
    "parallel_hybrid",
    "full_hybrid",
    "reactive_cache",
    "t1_plus_cloud",
    "local_only",
]


def run_variant(variant: str, manifest: str) -> bool:
    """Run a single benchmark variant. Returns True on success."""
    dyn = PROJECT_ROOT / DYNAMIC_DIR
    if dyn.exists():
        shutil.rmtree(dyn)

    cmd = [
        sys.executable,
        "benchmark/benchmark.py",
        "--manifest-file", manifest,
        "--mode", "full",
        "--variant", variant,
        "--top-k", "5",
    ]

    print(f"\n{'='*70}")
    print(f"  QReCC — {variant}")
    print(f"  Manifest: {manifest}")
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
    parser = argparse.ArgumentParser(description="Run QReCC benchmarks")
    parser.add_argument(
        "--quick", action="store_true", default=True,
        help="Use 500-conversation quick manifest (default).",
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Use full 14K-conversation manifest (~6-9h per variant).",
    )
    parser.add_argument(
        "--variant", choices=VARIANTS, action="append", default=None,
        help="Variant(s) to run. Omit to run all.",
    )
    args = parser.parse_args()

    manifest = MANIFEST_FULL if args.full else MANIFEST_QUICK
    variants = args.variant or list(VARIANTS)

    print(f"QReCC benchmark — manifest: {manifest}")
    print(f"Variants: {variants}")

    results = {}
    for v in variants:
        results[v] = run_variant(v, manifest)

    print(f"\n{'='*70}")
    print("SUMMARY — QReCC")
    print(f"{'='*70}")
    for v, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {v:25s} {status}")

    all_ok = all(results.values())
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
