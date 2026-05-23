#!/usr/bin/env python3
"""Run all external retriever baselines sequentially."""
import subprocess, sys, time
from pathlib import Path

PYTHON = r"C:\Users\makar\miniconda3\python.exe"
SCRIPT = r"C:\Users\makar\new_vdb_testing\scripts\run_baselines.py"
WORKDIR = r"C:\Users\makar\new_vdb_testing"

MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/multi-qa-mpnet-base-dot-v1",
]

WORKLOADS = ["qrecc", "beir/nfcorpus", "beir/scifact"]

results = []
for model in MODELS:
    for workload in WORKLOADS:
        model_slug = model.replace("/", "_")
        print(f"\n{'='*70}")
        print(f"  RUNNING: {model_slug} on {workload}")
        print(f"{'='*70}")
        start = time.time()
        result = subprocess.run(
            [PYTHON, SCRIPT, "--method", "retriever", "--model", model, "--workload", workload],
            cwd=WORKDIR, capture_output=False
        )
        elapsed = time.time() - start
        status = "OK" if result.returncode == 0 else f"FAIL({result.returncode})"
        print(f"\n{status}: {model_slug}/{workload} in {elapsed/60:.1f} min")
        results.append({"model": model, "workload": workload, "elapsed": elapsed, "status": status})

print("\n\nALL RETRIEVER BASELINES COMPLETE")
for r in results:
    print(f"  {r['model']}/{r['workload']}: {r['status']} ({r['elapsed']/60:.1f} min)")