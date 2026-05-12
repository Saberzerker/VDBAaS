#!/usr/bin/env python3
"""Gate threshold sweep runner.

Runs a grid of gate thresholds × variants × datasets for pre- or post-Step7 phases.

Usage:
    python scripts/run_gate_sweep.py --phase pre --datasets nfcorpus scifact
    python scripts/run_gate_sweep.py --phase post --datasets qrecc --gate-start 0.84 --gate-end 0.92

Sweep grid:
    Variants:  parallel_hybrid, full_hybrid, reactive_cache
    Gates:     [0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.90, 0.92, 0.95]
    Datasets:  nfcorpus, scifact, treccovid, qrecc
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

DATASET_CONFIG = {
    "nfcorpus": {
        "manifest": "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl",
        "dynamic_dir": "data/workloads/beir/nfcorpus/dynamic",
    },
    "scifact": {
        "manifest": "benchmark/workloads/beir/scifact/queries_manifest.jsonl",
        "dynamic_dir": "data/workloads/beir/scifact/dynamic",
    },
    "treccovid": {
        "manifest": "benchmark/workloads/beir/trec-covid/queries_manifest.jsonl",
        "dynamic_dir": "data/workloads/beir/trec-covid/dynamic",
    },
    "qrecc": {
        "manifest": "benchmark/workloads/qrecc/session_manifest_quick.jsonl",
        "dynamic_dir": "data/workloads/qrecc/dynamic",
    },
}

SWEEP_VARIANTS = ["parallel_hybrid", "full_hybrid", "reactive_cache"]

DEFAULT_GATES = [0.80, 0.82, 0.84, 0.85, 0.86, 0.88, 0.90, 0.92, 0.95]


def run_single(
    dataset: str,
    variant: str,
    gate_threshold: float,
    phase: str,
) -> dict:
    """Run a single benchmark configuration. Returns result summary."""
    cfg = DATASET_CONFIG[dataset]
    dyn = PROJECT_ROOT / cfg["dynamic_dir"]

    # Clean dynamic state between runs
    if dyn.exists():
        shutil.rmtree(dyn)

    # Determine output name
    gate_str = f"{gate_threshold:.2f}".replace(".", "")
    output_name = f"{dataset}_{variant}_gate{gate_str}_{phase}"

    cmd = [
        sys.executable,
        "benchmark/benchmark.py",
        "--manifest-file", cfg["manifest"],
        "--mode", "full",
        "--variant", variant,
        "--top-k", "5",
        "--gate-threshold", str(gate_threshold),
        "--output-name", output_name,
    ]

    print(f"\n{'='*70}")
    print(f"  {dataset} / {variant} / gate={gate_threshold:.2f} / {phase}")
    print(f"{'='*70}")

    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - start

    success = result.returncode == 0

    return {
        "dataset": dataset,
        "variant": variant,
        "gate_threshold": gate_threshold,
        "phase": phase,
        "success": success,
        "elapsed_s": elapsed,
        "output_name": output_name,
    }


def main():
    parser = argparse.ArgumentParser(description="Run gate threshold sweep")
    parser.add_argument(
        "--phase", choices=["pre", "post"], required=True,
        help="pre = before Step 7, post = after Step 7",
    )
    parser.add_argument(
        "--datasets", nargs="+",
        default=list(DATASET_CONFIG.keys()),
        choices=list(DATASET_CONFIG.keys()),
        help="Datasets to sweep",
    )
    parser.add_argument(
        "--variants", nargs="+",
        default=SWEEP_VARIANTS,
        choices=SWEEP_VARIANTS,
        help="Variants to sweep",
    )
    parser.add_argument(
        "--gates", nargs="+", type=float,
        default=DEFAULT_GATES,
        help="Gate thresholds to sweep",
    )
    parser.add_argument(
        "--gate-start", type=float, default=None,
        help="Override: start of gate range (inclusive)",
    )
    parser.add_argument(
        "--gate-end", type=float, default=None,
        help="Override: end of gate range (inclusive)",
    )
    parser.add_argument(
        "--continue-from", type=str, default=None,
        help="Resume from a previous sweep log (JSON)",
    )
    args = parser.parse_args()

    # Build sweep grid
    gates = args.gates
    if args.gate_start is not None:
        gates = [g for g in gates if g >= args.gate_start]
    if args.gate_end is not None:
        gates = [g for g in gates if g <= args.gate_end]

    # Build run list
    runs = []
    for dataset in args.datasets:
        for variant in args.variants:
            for gate in gates:
                runs.append((dataset, variant, gate))

    # Resume support
    completed = set()
    if args.continue_from:
        with open(args.continue_from) as f:
            log = json.load(f)
        for entry in log.get("results", []):
            if entry["success"]:
                completed.add((entry["dataset"], entry["variant"], entry["gate_threshold"]))

    total = len(runs)
    remaining = [(d, v, g) for d, v, g in runs if (d, v, g) not in completed]
    skipped = total - len(remaining)

    print(f"\nGATE SWEEP — {args.phase.upper()}_STEP7")
    print(f"Grid: {len(args.datasets)} datasets × {len(args.variants)} variants × {len(gates)} gates = {total} runs")
    if skipped:
        print(f"Resuming: {skipped} already completed, {len(remaining)} remaining")
    else:
        print(f"Total: {total} runs")

    # Run
    results = []
    for i, (dataset, variant, gate) in enumerate(remaining, 1):
        print(f"\n--- Run {i}/{len(remaining)} ---")
        r = run_single(dataset, variant, gate, args.phase)
        results.append(r)

        # Save incremental log
        log_path = PROJECT_ROOT / "benchmark" / "results" / f"sweep_{args.phase}_step7_log.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        all_results = []
        if args.continue_from:
            with open(args.continue_from) as f:
                prev = json.load(f)
            all_results = prev.get("results", [])
        all_results.extend(results)
        with open(log_path, "w") as f:
            json.dump({
                "phase": args.phase,
                "total_runs": total,
                "completed": len(all_results),
                "results": all_results,
            }, f, indent=2)

    # Summary
    print(f"\n{'='*70}")
    print(f"SWEEP COMPLETE — {args.phase.upper()}_STEP7")
    print(f"{'='*70}")
    passed = sum(1 for r in results if r["success"])
    failed = sum(1 for r in results if not r["success"])
    print(f"  Passed: {passed}/{len(results)}")
    print(f"  Failed: {failed}/{len(results)}")
    total_time = sum(r["elapsed_s"] for r in results)
    print(f"  Total time: {total_time/3600:.1f} hrs")

    if failed:
        print("\n  FAILED RUNS:")
        for r in results:
            if not r["success"]:
                print(f"    {r['dataset']}/{r['variant']}/gate={r['gate_threshold']:.2f}")

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
