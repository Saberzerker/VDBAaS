"""
Diagnostic: Run 3 passes, log best_local_similarity for 11 problem queries on P3.
"""
import json
import sys
import os
import time
import logging
import numpy as np

logging.basicConfig(level=logging.WARNING)

from src.config import config
config.GATE_THRESHOLD = 0.90

from benchmark.benchmark import HybridVDBBenchmark

PROBLEM_QUERIES = {
    "QReCC-6-3", "QReCC-8-4", "QReCC-11-1", "QReCC-18-6",
    "QReCC-21-3", "QReCC-23-8", "QReCC-33-7", "QReCC-46-1",
    "QReCC-53-2", "QReCC-57-1", "QReCC-63-7",
}

bench = HybridVDBBenchmark(
    test_mode="full",
    manifest_file="benchmark/workloads/qrecc/session_manifest_medium.jsonl",
    variant="full_hybrid",
)
bench.initialize_vdb_system()

# Load queries using benchmark's own method
query_ids, query_texts, query_embeddings, query_types, expected_ids, query_metadata = bench.get_queries()

print(f"\nLoaded {len(query_ids)} queries")

# Run 3 passes
all_problem_data = []
all_p3_sims = []

for pass_num in range(1, 4):
    print(f"\n--- Pass {pass_num} ---")
    pass_problem_data = []
    pass_sims = []

    for i in range(len(query_ids)):
        qid = query_ids[i]
        qtext = query_texts[i]
        qvec = query_embeddings[i]

        result = bench.router.search(
            query_vector=qvec, query_id=qid, query_text=qtext, k=5
        )

        bls = result.get("best_local_similarity", 0.0)

        if pass_num == 3:
            pass_sims.append(bls)

            if qid in PROBLEM_QUERIES:
                gs = result.get("gate_signal", 0.0)
                gt = result.get("gate_threshold", 0.0)
                gbc = result.get("gate_best_cosine", 0.0)
                gbbn = result.get("gate_best_bm25_norm", 0.0)
                src = result.get("source", "unknown")
                qf = result.get("quality_floor_reject", False)
                pass_problem_data.append({
                    "qid": qid,
                    "best_local_similarity": bls,
                    "gate_signal": gs,
                    "gate_threshold": gt,
                    "gate_best_cosine": gbc,
                    "gate_best_bm25_norm": gbbn,
                    "source": src,
                    "quality_floor_reject": qf,
                })

    if pass_num == 3:
        all_problem_data = pass_problem_data
        all_p3_sims = pass_sims

    print(f"  Anchors: {len(bench.router.anchor_system.anchors)}, "
          f"Cache: {bench.router.local_vdb.get_dynamic_count()}")

# Print diagnostics
print(f"\n{'='*95}")
print("PROBLEM QUERY DIAGNOSTICS (P3)")
print(f"{'='*95}")

if all_problem_data:
    print(f"{'Query':<15} {'best_sim':>10} {'gate_sig':>10} {'gate_thr':>10} {'cosine':>10} {'bm25_n':>10} {'source':<20} {'floor':>6}")
    print("-" * 95)

    for d in sorted(all_problem_data, key=lambda x: x["best_local_similarity"]):
        print(f"{d['qid']:<15} {d['best_local_similarity']:>10.4f} {d['gate_signal']:>10.4f} "
              f"{d['gate_threshold']:>10.4f} {d['gate_best_cosine']:>10.4f} "
              f"{d['gate_best_bm25_norm']:>10.4f} {d['source']:<20} {str(d['quality_floor_reject']):>6}")

    min_sim = min(d["best_local_similarity"] for d in all_problem_data)
    max_sim = max(d["best_local_similarity"] for d in all_problem_data)
    print(f"\nProblem queries best_local_similarity range: {min_sim:.4f} - {max_sim:.4f}")

    print(f"\nFloor sweep:")
    for floor in [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
        caught = sum(1 for d in all_problem_data if d["best_local_similarity"] < floor)
        total_caught = sum(1 for s in all_p3_sims if s < floor)
        print(f"  Floor {floor:.2f}: catches {caught}/11 problem, forces {total_caught}/500 total to cloud")
else:
    print("No problem queries found in this run state.")
    all_sims_arr = np.array([s for s in all_p3_sims if s > 0])
    if len(all_sims_arr) > 0:
        print(f"\nAll queries best_local_similarity distribution (P3):")
        for p in [5, 10, 25, 50, 75, 90, 95]:
            print(f"  P{p}: {np.percentile(all_sims_arr, p):.4f}")
        print(f"  Min: {all_sims_arr.min():.4f}, Max: {all_sims_arr.max():.4f}, Mean: {all_sims_arr.mean():.4f}")

    print(f"\nFloor sweep (total queries forced to cloud):")
    for floor in [0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
        total_caught = sum(1 for s in all_p3_sims if s < floor)
        print(f"  Floor {floor:.2f}: forces {total_caught}/500 queries to cloud")
