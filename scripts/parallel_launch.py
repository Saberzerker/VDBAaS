#!/usr/bin/env python3
"""
Parallel benchmark launcher — 5 variants × 1 cluster each, truly parallel.

Usage:
    # Print copy-paste commands for 5 terminals:
    python scripts/parallel_launch.py print-commands --dataset qrecc

    # Run all 5 in parallel from this script (threaded):
    python scripts/parallel_launch.py run --dataset qrecc

    # Single variant on specific cluster (foreground):
    python scripts/parallel_launch.py single --dataset qrecc --variant full_hybrid --cluster 1
"""
import subprocess, os, sys, time, threading, shutil
from pathlib import Path

PROJECT = Path(r"C:\Users\makar\new_vdb_testing")
PYTHON = r"C:\Users\makar\miniconda3\python.exe"
LOG_DIR = PROJECT / "benchmark" / "results" / "parallel_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

CLUSTERS = [
    {"name": "c1", "url": "https://6745991f-e95e-4e07-8dfe-87acb7305012.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZmMwZTc4NTEtZmUxYi00NGU5LWJhZjQtNTYwZWM0M2Q3MWQ0In0.FcldBhadRIChav4kskFGJYUaMOHlSJInTYJ6e_nfwms"},
    {"name": "c2", "url": "https://c31bd572-4233-4447-a0f8-bf2b2b879258.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6Y2NkNzkzNzItNTEwYy00ZGQ5LWI4OGItOTZjMzE3OTkyOTczIn0.V2iQIGEAouaW-Z5sg8pCO0vl2bBMvgxv_VDMWWAA0es"},
    {"name": "c3", "url": "https://6a98c5fa-388d-4807-b967-a7db97f9e31e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ODhiMmU2NzQtOWJhMy00NTQ5LWI5NjgtNzZiZTQzN2YyNDY5In0.NXuumo13SuEEoo_ISZ61PtHBDZL6lJcT6OWYvGSPi2c"},
    {"name": "c4", "url": "https://4ecdc2ff-ba3a-46cf-b8a4-59efcb589ab3.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NTdmYWE4YTgtMDFkYy00NWNmLWEwOTQtMTA1ZjI3MDM3ZGVjIn0.44ZpuKeF7Fw63zmWVfMilYl2j1kJDNA3GHHgZC17Tg8"},
    {"name": "c5", "url": "https://191f45e7-f706-416d-b0b6-d7cd1ac88ecb.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZDZjNjUxYjMtNGVjOC00ZGQzLTg1ZjUtYWIxZDRhZjIyMGMwIn0.XaUb6nsacv9HBLvDhzzYN7XFhWfO5aMBx7De8p9p4lc"},
    {"name": "c6", "url": "https://f1343199-5b6d-4d58-bd0e-64e6ca2aa76e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NjdjZDJiNjYtY2Q0Mi00YzQ4LTkyYjQtMjU2YzhjZTU0MWY2In0.kZ7OPMDkZofAYYlQgXlhUbH95FySZ_46Ey8h0LdnURc"},
]

# 5 validation variants, mapped to clusters 1-5
VARIANTS = ["cloud_only", "true_lru", "reactive_cache", "full_hybrid", "parallel_hybrid"]

# Dataset configs: (collection_name, manifest_path)
DATASETS = {
    "qrecc": ("hybrid_vdb_qrecc", "benchmark/workloads/qrecc/session_manifest_quick.jsonl"),
    "qrecc-full": ("hybrid_vdb_qrecc", "benchmark/workloads/qrecc/session_manifest.jsonl"),
    "nfcorpus": ("hybrid_vdb_beir_nfcorpus", "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl"),
    "scifact": ("hybrid_vdb_beir_scifact", "benchmark/workloads/beir/scifact/queries_manifest.jsonl"),
}

# cloud_only and true_lru don't use Tier 2 — cold-start is irrelevant
COLD_START_VARIANTS = {"reactive_cache", "full_hybrid", "parallel_hybrid"}


def make_env(cluster, collection):
    return {
        **os.environ,
        "QDRANT_URL": cluster["url"],
        "QDRANT_API_KEY": cluster["key"],
        "QDRANT_COLLECTION": collection,
    }


def build_cmd(variant, dataset, cold_start=True):
    """Build the benchmark command for a variant+dataset combo."""
    collection, manifest = DATASETS[dataset]
    # Per parallel-safety fix: each variant gets its own isolated dynamic/ dir.
    # Without this, concurrent variants corrupt each other's FAISS indices.
    workload_dir = str(Path(PROJECT / manifest).parent.parent)
    dynamic_override = f"{workload_dir}/dynamic_{variant}"
    cmd = [
        PYTHON, "-m", "benchmark.benchmark",
        "--variant", variant,
        "--manifest-file", str(PROJECT / manifest),
        "--top-k", "5",
        "--collection-name", collection,
        "--output-name", f"validation/{dataset}_{variant}",
        "--dynamic-dir-override", dynamic_override,
    ]
    if cold_start and variant in COLD_START_VARIANTS:
        cmd.append("--cold-start")
    return cmd


def run_single(variant, cluster_idx, dataset, cold_start=True):
    """Run a single variant on a specific cluster. Foreground, stdout visible."""
    cluster = CLUSTERS[cluster_idx]
    collection, _ = DATASETS[dataset]
    cmd = build_cmd(variant, dataset, cold_start)
    env = make_env(cluster, collection)
    label = f"{dataset}/{variant}@{cluster['name']}"
    print(f"[START] {label}")
    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT), env=env)
    elapsed = time.time() - start
    status = "PASS" if result.returncode == 0 else f"FAIL(rc={result.returncode})"
    print(f"[{status}] {label} — {elapsed:.0f}s")
    return result.returncode


def run_threaded(cmd, cwd, env, label, log_path, results):
    """Run in a thread — write stdout+stderr to log file."""
    t0 = time.time()
    with open(log_path, "w") as log:
        log.write(f"CMD: {' '.join(cmd)}\n")
        log.write(f"START: {time.strftime('%H:%M:%S')}\n\n")
        log.flush()
        try:
            p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
            p.wait(timeout=7200)
            elapsed = time.time() - t0
            status = "PASS" if p.returncode == 0 else f"FAIL(rc={p.returncode})"
        except subprocess.TimeoutExpired:
            p.kill()
            elapsed = time.time() - t0
            status = "TIMEOUT"
    results[label] = {"status": status, "elapsed": f"{elapsed:.0f}s", "log": str(log_path)}
    print(f"[{status}] {label} — {elapsed:.0f}s")


def print_commands(dataset):
    """Print copy-paste commands for 5 terminal windows."""
    collection, _ = DATASETS[dataset]
    print(f"# === 5 PARALLEL FOREGROUND COMMANDS for {dataset} ===")
    print(f"# Copy each line into a separate terminal window.\n")

    for i, variant in enumerate(VARIANTS):
        cluster = CLUSTERS[i]
        cmd = build_cmd(variant, dataset)
        env_parts = [
            f'$env:QDRANT_URL="{cluster["url"]}"',
            f'$env:QDRANT_API_KEY="{cluster["key"]}"',
            f'$env:QDRANT_COLLECTION="{collection}"',
        ]
        print(f"# Terminal {i+1}: {variant} on {cluster['name']}")
        print(" ; ".join(env_parts))
        print(" ".join(cmd))
        print()


def run_all_parallel(dataset):
    """Run all 5 variants in parallel using threads + log files."""
    collection, _ = DATASETS[dataset]
    jobs = []

    for i, variant in enumerate(VARIANTS):
        cluster = CLUSTERS[i]
        cmd = build_cmd(variant, dataset)
        env = make_env(cluster, collection)
        label = f"{dataset}/{variant}@{cluster['name']}"
        log = LOG_DIR / f"{dataset}_{variant}.log"
        jobs.append((cmd, str(PROJECT), env, label, log))

    results = {}
    threads = []
    for cmd, cwd, env, label, log_path in jobs:
        t = threading.Thread(target=run_threaded, args=(cmd, cwd, env, label, log_path, results))
        t.start()
        threads.append(t)
        print(f"[LAUNCHED] {label}")

    print(f"\n{len(threads)} runs in parallel. Waiting...\n")
    for t in threads:
        t.join()

    print("\n=== SUMMARY ===")
    for label, info in results.items():
        print(f"  {label}: {info['status']} ({info['elapsed']})")

    fails = [l for l, i in results.items() if not i["status"].startswith("PASS")]
    if fails:
        print(f"\n{len(fails)} FAILED — check logs:")
        for f in fails:
            print(f"  {results[f]['log']}")


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  parallel_launch.py print-commands --dataset qrecc     # Print 5 commands")
        print("  parallel_launch.py run --dataset qrecc                # Run all 5 threaded")
        print("  parallel_launch.py single --dataset qrecc --variant full_hybrid --cluster 0  # Single run")
        print(f"\nDatasets: {', '.join(DATASETS.keys())}")
        print(f"Variants: {', '.join(VARIANTS)}")
        print(f"Clusters: c1-c{len(CLUSTERS)} (indices 0-{len(CLUSTERS)-1})")
        sys.exit(1)

    action = sys.argv[1]

    # Parse common args
    dataset = "qrecc"
    variant = None
    cluster_idx = 0
    no_cold_start = False

    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == "--dataset" and i + 1 < len(sys.argv):
            dataset = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == "--variant" and i + 1 < len(sys.argv):
            variant = sys.argv[i + 1]
            i += 2
        elif sys.argv[i] == "--cluster" and i + 1 < len(sys.argv):
            cluster_idx = int(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == "--no-cold-start":
            no_cold_start = True
            i += 1
        else:
            i += 1

    if dataset not in DATASETS:
        print(f"Unknown dataset: {dataset}. Available: {list(DATASETS.keys())}")
        sys.exit(1)

    if action == "print-commands":
        print_commands(dataset)

    elif action == "run":
        run_all_parallel(dataset)

    elif action == "single":
        if variant is None:
            print("Error: --variant required for single mode")
            sys.exit(1)
        rc = run_single(variant, cluster_idx, dataset, cold_start=not no_cold_start)
        sys.exit(rc)

    else:
        print(f"Unknown action: {action}")
        print("Actions: print-commands, run, single")
        sys.exit(1)


if __name__ == "__main__":
    main()
