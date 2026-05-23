"""
Quick test: change MIN_LOCAL_QUALITY_FLOOR to various values
and check how many queries get forced to cloud.

Instead of running the full benchmark, I'll modify the benchmark
to log per-query best_local_similarity, then analyze offline.
"""
import json
import sys
import os
import time
import numpy as np

# Patch gate BEFORE any other src imports
from src.config import config
config.GATE_THRESHOLD = 0.90

from src.hybrid_router import HybridRouter

# Initialize
print("Initializing HybridRouter...")
router = HybridRouter(
    cloud_collection="hybrid_vdb_qrecc",
    gate_threshold=0.90,
)

# Load manifest
manifest = []
with open("benchmark/workloads/qrecc/session_manifest_medium.jsonl") as f:
    for line in f:
        if line.strip():
            manifest.append(json.loads(line))

# The 11 problem queries
PROBLEM_QUERIES = {
    "QReCC-6-3", "QReCC-8-4", "QReCC-11-1", "QReCC-18-6",
    "QReCC-21-3", "QReCC-23-8", "QReCC-33-7", "QReCC-46-1",
    "QReCC-53-2", "QReCC-57-1", "QReCC-63-7",
}

# Run all queries, log best_local_similarity for problem queries
print(f"Running {len(manifest)} queries...")
problem_data = []

for i, entry in enumerate(manifest):
    qid = f"QReCC-{entry.get('conversation_id', '')}-{entry.get('turn', '')}"
    query_text = entry.get("query", "")
    if not query_text:
        continue

    result = router.search(query_text, k=5, variant="full_hybrid")

    if qid in PROBLEM_QUERIES:
        bls = result.get("best_local_similarity", 0.0)
        gs = result.get("gate_signal", 0.0)
        gt = result.get("gate_threshold", 0.0)
        gbc = result.get("gate_best_cosine", 0.0)
        gbbn = result.get("gate_best_bm25_norm", 0.0)
        src = result.get("source", "unknown")
        problem_data.append({
            "qid": qid,
            "best_local_similarity": bls,
            "gate_signal": gs,
            "gate_threshold": gt,
            "gate_best_cosine": gbc,
            "gate_best_bm25_norm": gbbn,
            "source": src,
        })

print(f"\n{'='*80}")
print("PROBLEM QUERY DIAGNOSTICS")
print(f"{'='*80}")
print(f"{'Query':<15} {'best_sim':>10} {'gate_sig':>10} {'gate_thr':>10} {'cosine':>10} {'bm25_n':>10} {'source':<20}")
print("-" * 85)

for d in sorted(problem_data, key=lambda x: x["best_local_similarity"]):
    print(f"{d['qid']:<15} {d['best_local_similarity']:>10.4f} {d['gate_signal']:>10.4f} "
          f"{d['gate_threshold']:>10.4f} {d['gate_best_cosine']:>10.4f} "
          f"{d['gate_best_bm25_norm']:>10.4f} {d['source']:<20}")

# Also collect ALL queries' best_local_similarity for distribution
print(f"\n{'='*80}")
print("ALL QUERIES: best_local_similarity distribution")
print(f"{'='*80}")

# Reset and run again (system state changed)
# Actually, just analyze what we already have
# The problem queries' similarities tell us what floor we need

min_sim = min(d["best_local_similarity"] for d in problem_data)
max_sim = max(d["best_local_similarity"] for d in problem_data)
print(f"\nProblem queries best_local_similarity range: {min_sim:.4f} - {max_sim:.4f}")
print(f"\nTo catch ALL 11 queries, floor must be > {max_sim:.4f}")
print(f"To catch ANY queries, floor must be > {min_sim:.4f}")

# What floor would catch how many?
for floor in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9]:
    caught = sum(1 for d in problem_data if d["best_local_similarity"] < floor)
    print(f"  Floor {floor:.2f}: catches {caught}/11 problem queries")
