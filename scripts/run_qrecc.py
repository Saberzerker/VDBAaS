#!/usr/bin/env python3
"""Run benchmark variants on QReCC (session-ordered conversational retrieval).

QReCC is the primary dataset for evaluating the anchor-and-momentum system.
Use --quick for the 500-conversation manifest (~30 min per variant).
Use --full for the 14K-conversation manifest (~6-9 hours per variant).

Usage:
    python scripts/run_qrecc.py --quick                        # quick, all variants
    python scripts/run_qrecc.py --quick --variant cloud_only   # quick, single variant
    python scripts/run_qrecc.py --variant reactive_cache --gate-threshold 0.95
    python scripts/run_qrecc.py --variant reactive_cache --passes 3 --gate-threshold 0.95

Variants: cloud_only, parallel_hybrid, full_hybrid, reactive_cache, local_only
Note: local_full and random_3pct are NOT session-ordered and not meaningful for QReCC.

This is a thin wrapper. Every tuning flag below is forwarded verbatim to
benchmark/benchmark.py (single pass) or scripts/multipass_benchmark.py
(--passes > 1), which are the real entry points.
"""

import argparse
import os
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
    "true_lru",
    "t1_plus_cloud",
    "local_only",
]

# multipass_benchmark.py only models variants that carry state across passes.
MULTIPASS_VARIANTS = {"reactive_cache", "parallel_hybrid", "full_hybrid"}


def build_env(args) -> dict:
    """Environment for the child process, with optional explicit cluster targeting."""
    env = os.environ.copy()
    if args.qdrant_url:
        env["QDRANT_URL"] = args.qdrant_url
    if args.qdrant_api_key:
        env["QDRANT_API_KEY"] = args.qdrant_api_key
    return env


def build_cmd(variant: str, manifest: str, args) -> list:
    """Assemble the child command, forwarding all passthrough flags."""
    if args.passes > 1:
        if variant not in MULTIPASS_VARIANTS:
            return []
        cmd = [
            sys.executable, "scripts/multipass_benchmark.py",
            "--manifest", manifest,
            "--variant", variant,
            "--passes", str(args.passes),
            "--top-k", str(args.top_k),
        ]
        if args.gate_threshold is not None:
            cmd += ["--gate-threshold", str(args.gate_threshold)]
        if args.output_name:
            cmd += ["--output-name", args.output_name]
        return cmd

    cmd = [
        sys.executable, "benchmark/benchmark.py",
        "--manifest-file", manifest,
        "--mode", "full",
        "--variant", variant,
        "--top-k", str(args.top_k),
    ]
    if args.gate_threshold is not None:
        cmd += ["--gate-threshold", str(args.gate_threshold)]
    if args.output_name:
        cmd += ["--output-name", args.output_name]
    if args.collection_name:
        cmd += ["--collection-name", args.collection_name]
    if args.dynamic_dir_override:
        cmd += ["--dynamic-dir-override", args.dynamic_dir_override]
    if args.tier2_percent is not None:
        cmd += ["--tier2-percent", str(args.tier2_percent)]
    if args.cold_start:
        cmd += ["--cold-start"]
    return cmd


def run_variant(variant: str, manifest: str, args) -> bool:
    """Run a single benchmark variant. Returns True on success."""
    # --cold-start and --dynamic-dir-override handle Tier 2 state themselves;
    # only wipe the shared default dir when neither is in play.
    if not args.cold_start and not args.dynamic_dir_override:
        dyn = PROJECT_ROOT / DYNAMIC_DIR
        if dyn.exists():
            shutil.rmtree(dyn)

    cmd = build_cmd(variant, manifest, args)
    if not cmd:
        print(f"  SKIP ({variant}) — multipass supports only {sorted(MULTIPASS_VARIANTS)}")
        return True

    print(f"\n{'='*70}")
    print(f"  QReCC — {variant}" + (f" ({args.passes} passes)" if args.passes > 1 else ""))
    print(f"  Manifest: {manifest}")
    print(f"  Command:  {' '.join(cmd[1:])}")
    print(f"{'='*70}")

    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=build_env(args))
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
    parser.add_argument(
        "--passes", type=int, default=1,
        help="Number of passes. >1 routes to scripts/multipass_benchmark.py.",
    )
    parser.add_argument(
        "--manifest", default=None,
        help="Explicit manifest path, overriding --quick/--full.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--gate-threshold", type=float, default=None,
        help="Override GATE_INITIAL_THRESHOLD. Only affects gate-dependent variants.",
    )
    parser.add_argument("--output-name", default=None, help="Override output directory name.")
    parser.add_argument("--collection-name", default=None, help="Qdrant collection override.")
    parser.add_argument(
        "--dynamic-dir-override", default=None,
        help="Isolated Tier 2 dir. REQUIRED when running variants concurrently.",
    )
    parser.add_argument("--tier2-percent", type=float, default=None)
    parser.add_argument(
        "--cold-start", action="store_true",
        help="Start with an empty Tier 2 (delegated to benchmark.py).",
    )
    parser.add_argument("--qdrant-url", default=None, help="Cluster override for this run.")
    parser.add_argument("--qdrant-api-key", default=None, help="API key for --qdrant-url.")
    args = parser.parse_args()

    if args.output_name and args.variant and len(args.variant) > 1:
        parser.error("--output-name is single-run only; it would collide across variants.")

    manifest = args.manifest or (MANIFEST_FULL if args.full else MANIFEST_QUICK)
    variants = args.variant or list(VARIANTS)

    print(f"QReCC benchmark — manifest: {manifest}")
    print(f"Variants: {variants}")

    results = {}
    for v in variants:
        results[v] = run_variant(v, manifest, args)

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
