"""
Master benchmark runner — executes all QReCC benchmarks sequentially.
Designed to run unattended. Logs progress to master_benchmark_log.txt.

Execution order:
  1. Seed 2nd Qdrant cluster with QReCC corpus
  2. cloud_only baseline (full 3481 queries)
  3. local_only baseline (full 3481 queries)
  4. reactive_cache multi-pass (3 passes × 3481 queries)
  5. parallel_hybrid multi-pass (3 passes × 3481 queries)
  6. full_hybrid multi-pass (3 passes × 3481 queries)

All using gate=0.86 (calibrated from smoke sweep).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

LOG_FILE = Path("benchmark/results/master_benchmark_log.txt")
MANIFEST = "benchmark/workloads/qrecc/session_manifest_quick.jsonl"
GATE = 0.86
PASSES = 3
TOP_K = 5

results_log = []


def log(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd: list[str], label: str, timeout: int = 3600) -> bool:
    """Run a command, log output, return True on success."""
    log(f"=== START: {label} ===")
    log(f"CMD: {' '.join(str(c) for c in cmd)}")
    start = time.time()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=False,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
        )
        elapsed = time.time() - start
        ok = proc.returncode == 0
        status = "OK" if ok else f"FAIL (rc={proc.returncode})"
        log(f"=== {status}: {label} ({elapsed:.0f}s) ===")
        results_log.append({"label": label, "status": status, "elapsed_s": elapsed})
        return ok
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        log(f"=== TIMEOUT: {label} ({elapsed:.0f}s) ===")
        results_log.append({"label": label, "status": "TIMEOUT", "elapsed_s": elapsed})
        return False
    except Exception as e:
        elapsed = time.time() - start
        log(f"=== ERROR: {label} ({elapsed:.0f}s): {e} ===")
        results_log.append({"label": label, "status": f"ERROR: {e}", "elapsed_s": elapsed})
        return False


def main():
    log("=" * 70)
    log("MASTER BENCHMARK RUNNER — QReCC Full Suite")
    log(f"Gate: {GATE}, Passes: {PASSES}, Manifest: {MANIFEST}")
    log("=" * 70)

    # ---------------------------------------------------------------
    # STEP 1: Seed 2nd Qdrant cluster
    # seed_cloud.py reads from .env, so we override env vars
    # ---------------------------------------------------------------
    log("STEP 1: Seeding 2nd Qdrant cluster with QReCC corpus")
    seed_cmd = [
        sys.executable, "scripts/seed_cloud.py",
        "--workload-dir", "benchmark/workloads/qrecc",
        "--yes",
        "--skip-existing",
    ]
    seed_env = {
        **dict(os.environ),
        "QDRANT_URL": "https://74c289f9-0aa6-4658-9d3f-c3d0bef2f699.eu-west-1-0.aws.cloud.qdrant.io:6333",
        "QDRANT_API_KEY": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NTczNDljMjYtYjFhMi00ZmQ0LWFjODUtMGM2MmFlYmYzMTljIn0.DpShQBjq052qrWFAb7qjLE4OOI8ncsEOD38zrwY7h1s",
    }
    log(f"CMD: {' '.join(str(c) for c in seed_cmd)}")
    start = time.time()
    try:
        proc = subprocess.run(seed_cmd, env=seed_env, timeout=1800, encoding="utf-8", errors="replace")
        elapsed = time.time() - start
        ok = proc.returncode == 0
        status = "OK" if ok else f"FAIL (rc={proc.returncode})"
        log(f"=== {status}: seed_2nd_cluster ({elapsed:.0f}s) ===")
        results_log.append({"label": "seed_2nd_cluster", "status": status, "elapsed_s": elapsed})
    except Exception as e:
        elapsed = time.time() - start
        log(f"=== ERROR: seed_2nd_cluster ({elapsed:.0f}s): {e} ===")
        results_log.append({"label": "seed_2nd_cluster", "status": f"ERROR: {e}", "elapsed_s": elapsed})

    # ---------------------------------------------------------------
    # STEP 2: cloud_only baseline (standard benchmark.py)
    # ---------------------------------------------------------------
    log("STEP 2: cloud_only baseline on full QReCC")
    run_cmd(
        [
            sys.executable, "benchmark/benchmark.py",
            "--manifest-file", MANIFEST,
            "--mode", "full",
            "--variant", "cloud_only",
            "--top-k", str(TOP_K),
            "--output-name", "qrecc_cloud_only_final",
        ],
        "cloud_only_baseline",
        timeout=3600,
    )

    # ---------------------------------------------------------------
    # STEP 3: local_only baseline
    # ---------------------------------------------------------------
    log("STEP 3: local_only baseline on full QReCC")
    run_cmd(
        [
            sys.executable, "benchmark/benchmark.py",
            "--manifest-file", MANIFEST,
            "--mode", "full",
            "--variant", "local_full",
            "--top-k", str(TOP_K),
            "--output-name", "qrecc_local_full_final",
        ],
        "local_only_baseline",
        timeout=3600,
    )

    # ---------------------------------------------------------------
    # STEP 4: reactive_cache multi-pass
    # ---------------------------------------------------------------
    log("STEP 4: reactive_cache multi-pass (3 passes, gate=0.86)")
    run_cmd(
        [
            sys.executable, "scripts/multipass_benchmark.py",
            "--manifest", MANIFEST,
            "--passes", str(PASSES),
            "--gate-threshold", str(GATE),
            "--variant", "reactive_cache",
            "--top-k", str(TOP_K),
            "--output-name", "qrecc_reactive_cache_final",
        ],
        "reactive_cache_multipass",
        timeout=3600,
    )

    # ---------------------------------------------------------------
    # STEP 5: parallel_hybrid multi-pass
    # ---------------------------------------------------------------
    log("STEP 5: parallel_hybrid multi-pass (3 passes, gate=0.86)")
    run_cmd(
        [
            sys.executable, "scripts/multipass_benchmark.py",
            "--manifest", MANIFEST,
            "--passes", str(PASSES),
            "--gate-threshold", str(GATE),
            "--variant", "parallel_hybrid",
            "--top-k", str(TOP_K),
            "--output-name", "qrecc_parallel_hybrid_final",
        ],
        "parallel_hybrid_multipass",
        timeout=3600,
    )

    # ---------------------------------------------------------------
    # STEP 6: full_hybrid multi-pass
    # ---------------------------------------------------------------
    log("STEP 6: full_hybrid multi-pass (3 passes, gate=0.86)")
    run_cmd(
        [
            sys.executable, "scripts/multipass_benchmark.py",
            "--manifest", MANIFEST,
            "--passes", str(PASSES),
            "--gate-threshold", str(GATE),
            "--variant", "full_hybrid",
            "--top-k", str(TOP_K),
            "--output-name", "qrecc_full_hybrid_final",
        ],
        "full_hybrid_multipass",
        timeout=3600,
    )

    # ---------------------------------------------------------------
    # FINAL SUMMARY
    # ---------------------------------------------------------------
    log("=" * 70)
    log("MASTER RUN COMPLETE — SUMMARY")
    log("=" * 70)
    for r in results_log:
        log(f"  {r['status']:>12}  {r['label']}  ({r['elapsed_s']:.0f}s)")
    log("=" * 70)

    # Save summary JSON
    summary_path = Path("benchmark/results/master_run_summary.json")
    with open(summary_path, "w") as f:
        json.dump(results_log, f, indent=2)
    log(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
