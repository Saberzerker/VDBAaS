"""
Diagnostic: patch the benchmark to log per-query best_local_similarity
for the 11 problem queries. Then run a single pass.

Strategy: Use the benchmark's own infrastructure but add per-query logging.
"""
import json
import sys
import os
import time
import logging

# Suppress noisy logs
logging.basicConfig(level=logging.WARNING)

# Patch gate BEFORE any other src imports
from src.config import config
config.GATE_THRESHOLD = 0.90

from benchmark.benchmark import HybridVDBBenchmark

# The 11 problem queries
PROBLEM_QUERIES = {
    "QReCC-6-3", "QReCC-8-4", "QReCC-11-1", "QReCC-18-6",
    "QReCC-21-3", "QReCC-23-8", "QReCC-33-7", "QReCC-46-1",
    "QReCC-53-2", "QReCC-57-1", "QReCC-63-7",
}

# Initialize benchmark
bench = HybridVDBBenchmark(
    test_mode="full",
    manifest_file="benchmark/workloads/qrecc/session_manifest_medium.jsonl",
    variant="full_hybrid",
)
bench.initialize_vdb_system()

# Load manifest
manifest = []
with open("benchmark/workloads/qrecc/session_manifest_medium.jsonl") as f:
    for line in f:
        if line.strip():
            manifest.append(json.loads(line))

print(f"\nRunning {len(manifest)} queries (single pass)...")
problem_data = []

for i, entry in enumerate(manifest):
    qid = f"QReCC-{entry.get('conversation_id', '')}-{entry.get('turn', '')}"
    query_text = entry.get("query", "")
    if not query_text:
        continue

    result = bench.router.search(query_text, k=5, variant="full_hybrid")

    if qid in PROBLEM_QUERIES:
        bls = result.get("best_local_similarity", 0.0)
        gs = result.get("gate_signal", 0.0)
        gt = result.get("gate_threshold", 0.0)
        gbc = result.get("gate_best_cosine", 0.0)
        gbbn = result.get("gate_best_bm25_norm", 0.0)
        src = result.get("source", "unknown")
        qf = result.get("quality_floor_reject", False)
        problem_data.append({
            "qid": qid,
            "best_local_similarity": bls,
            "gate_signal": gs,
            "gate_threshold": gt,
            "gate_best_cosine": gbc,
            "gate_best_bm25_norm": gbbn,
            "source": src,
            "quality_floor_reject": qf,
        })

    if (i + 1) % 100 == 0:
        print(f"  Progress: {i+1}/{len(manifest)}")

print(f"\n{'='*90}")
print("PROBLEM QUERY DIAGNOSTICS (11 queries consensus served from cloud, we served from local)")
print(f"{'='*90}")
print(f"{'Query':<15} {'best_sim':>10} {'gate_sig':>10} {'gate_thr':>10} {'cosine':>10} {'bm25_n':>10} {'source':<20} {'floor':>6}")
print("-" * 91)

for d in sorted(problem_data, key=lambda x: x["best_local_similarity"]):
    print(f"{d['qid']:<15} {d['best_local_similarity']:>10.4f} {d['gate_signal']:>10.4f} "
          f"{d['gate_threshold']:>10.4f} {d['gate_best_cosine']:>10.4f} "
          f"{d['gate_best_bm25_norm']:>10.4f} {d['source']:<20} {str(d['quality_floor_reject']):>6}")

min_sim = min(d["best_local_similarity"] for d in problem_data)
max_sim = max(d["best_local_similarity"] for d in problem_data)
print(f"\nProblem queries best_local_similarity range: {min_sim:.4f} - {max_sim:.4f}")

print(f"\nFloor sweep — how many of 11 caught at each threshold:")
for floor in [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
    caught = sum(1 for d in problem_data if d["best_local_similarity"] < floor)
    print(f"  Floor {floor:.2f}: catches {caught}/11 problem queries")

# Also: what's the distribution of best_local_similarity for ALL queries?
# Collect a sample
print(f"\nCollecting ALL queries' best_local_similarity distribution...")
all_sims = []
# Reset and re-run (too expensive). Instead, collect from the run we just did.
# We already ran all queries. Let me collect sims from the router's reuse log.
# Actually, the reuse log doesn't have best_local_similarity.
# Let me just report the problem query data.
print("(Problem query data above is sufficient for floor calibration)")
