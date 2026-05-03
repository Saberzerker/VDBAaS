#!/usr/bin/env python
"""Sweep epsilon × max_radius for NFCorpus query space.
Simulates anchor absorption using closest-match (actual algorithm).
Reports anchor count, basin sizes, Markov feasibility.
No cloud calls — runs in seconds on query embeddings.
"""
import sys, json
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.benchmark import HybridVDBBenchmark

manifest = str(PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus" / "queries_manifest.jsonl")
bench = HybridVDBBenchmark(
    test_mode="full", manifest_file=manifest, top_k=5,
    variant="parallel_hybrid", collection_name="hybrid_vdb_beir_nfcorpus",
)
bench.initialize_vdb_system()
qids, qtexts, qembs, qtypes, eids, qmeta = bench.get_queries()

Q = np.array(qembs, dtype="float32")
norms = np.linalg.norm(Q, axis=1, keepdims=True)
Q = Q / np.maximum(norms, 1e-10)
n = Q.shape[0]
print(f"Queries: {n}, dim: {Q.shape[1]}")

# Query-space distance stats for reference
from sklearn.metrics.pairwise import cosine_similarity
sim_matrix = cosine_similarity(Q)
dist_matrix = 1.0 - sim_matrix
upper_tri = dist_matrix[np.triu_indices(n, k=1)]
print(f"\nQuery-query distances: mean={upper_tri.mean():.4f}, P25={np.percentile(upper_tri, 25):.4f}, P50={np.percentile(upper_tri, 50):.4f}, P75={np.percentile(upper_tri, 75):.4f}")

# 1-NN distances for epsilon reference
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=2, metric="cosine").fit(Q)
nn_dists, _ = nn.kneighbors(Q)
nn1 = nn_dists[:, 1]
print(f"1-NN distances: mean={nn1.mean():.4f}, P25={np.percentile(nn1, 25):.4f}, P50={np.percentile(nn1, 50):.4f}, P75={np.percentile(nn1, 75):.4f}")

bench.router.shutdown()

def simulate_absorption(queries, epsilon, max_radius, prediction_threshold=0.70):
    """Simulate anchor absorption with closest-match (actual algorithm).
    
    Returns anchor stats: count, basin sizes, radii, Markov feasibility.
    """
    anchors = []  # (centroid, count, radius, query_ids)
    
    for i, q in enumerate(queries):
        # find_matching_anchor: closest basin within epsilon
        best_id = None
        best_dist = float('inf')
        
        for idx, (centroid, count, radius, qids) in enumerate(anchors):
            dist = 1.0 - np.dot(q, centroid)
            effective_threshold = min(radius + epsilon, max_radius)
            if dist <= effective_threshold and dist < best_dist:
                best_dist = dist
                best_id = idx
        
        if best_id is not None:
            # Absorb: update_anchor
            centroid, count, radius, qids = anchors[best_id]
            new_count = count + 1
            new_centroid = (count / new_count) * centroid + (1.0 / new_count) * q
            norm = np.linalg.norm(new_centroid)
            if norm > 0:
                new_centroid = new_centroid / norm
            new_radius = min(max(radius, best_dist), max_radius)
            anchors[best_id] = (new_centroid, new_count, new_radius, qids + [i])
        else:
            # Create new anchor
            anchors.append((q.copy(), 1, 0.0, [i]))
    
    counts = [a[1] for a in anchors]
    radii = [a[2] for a in anchors]
    
    # Markov feasibility: anchors with >=5 visits can learn transitions
    markov_feasible = sum(1 for c in counts if c >= 5)
    # Markov signal: total transitions from anchors with >=5 visits
    total_transitions = sum(c - 1 for c in counts if c >= 5)
    
    # Prediction accuracy simulation: for each query, check if it
    # would have matched a prediction from its anchor's centroid
    # (simplified: centroid similarity to next query in same basin)
    pred_matches = 0
    pred_attempts = 0
    for a in anchors:
        qids = a[3]
        centroid = a[0]
        for j in range(len(qids) - 1):
            pred_attempts += 1
            next_q = queries[qids[j + 1]]
            sim = np.dot(centroid, next_q)
            if sim >= prediction_threshold:
                pred_matches += 1
    
    pred_acc = pred_matches / max(pred_attempts, 1)
    
    return {
        "n_anchors": len(anchors),
        "counts": counts,
        "radii": radii,
        "markov_feasible": markov_feasible,
        "total_transitions": total_transitions,
        "pred_attempts": pred_attempts,
        "pred_accuracy": pred_acc,
        "avg_basin_size": np.mean(counts),
        "max_basin_size": np.max(counts),
        "median_basin_size": np.median(counts),
        "avg_radius": np.mean(radii),
        "median_radius": np.median(radii),
    }

# Sweep
epsilons = [0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15]
max_radii = [0.10, 0.12, 0.15, 0.18, 0.20, 0.25]

print(f"\n{'='*120}")
print(f"SWEEP: epsilon × max_radius (closest-match absorption, prediction_threshold=0.70)")
print(f"{'='*120}")
print(f"{'eps':>6} {'max_r':>6} {'anc':>5} {'avg_bs':>7} {'med_bs':>7} {'max_bs':>7} {'mk_feas':>7} {'trans':>6} {'avg_rad':>8} {'med_rad':>8} {'pred_acc':>8} {'verdict':>12}")
print("-" * 120)

results = []
for eps in epsilons:
    for max_r in max_radii:
        r = simulate_absorption(Q, eps, max_r)
        n_anc = r["n_anchors"]
        # Verdict: sweet spot is 20-50 anchors, markov_feasible >= 15, max_basin < 50
        if 20 <= n_anc <= 50 and r["markov_feasible"] >= 15 and r["max_basin_size"] < 50:
            verdict = "SWEET"
        elif 15 <= n_anc <= 60 and r["markov_feasible"] >= 10:
            verdict = "~ near"
        elif n_anc < 15:
            verdict = "too few"
        elif n_anc > 60:
            verdict = "too many"
        else:
            verdict = "?"
        
        print(f"{eps:>6.3f} {max_r:>6.2f} {n_anc:>5d} {r['avg_basin_size']:>7.1f} {r['median_basin_size']:>7.0f} {r['max_basin_size']:>7d} {r['markov_feasible']:>7d} {r['total_transitions']:>6d} {r['avg_radius']:>8.4f} {r['median_radius']:>8.4f} {r['pred_accuracy']:>8.1%} {verdict:>12}")
        results.append({"epsilon": eps, "max_radius": max_r, **r})

# Find best sweet spots
sweet = [r for r in results if 20 <= r["n_anchors"] <= 50 and r["markov_feasible"] >= 15 and r["max_basin_size"] < 50]
if sweet:
    print(f"\n{'='*80}")
    print("SWEET SPOT CANDIDATES (20-50 anchors, ≥15 Markov-feasible, max_basin < 50):")
    print(f"{'='*80}")
    # Sort by most Markov-feasible, then closest to 30 anchors
    sweet.sort(key=lambda r: (-r["markov_feasible"], abs(r["n_anchors"] - 30)))
    for r in sweet[:10]:
        print(f"  eps={r['epsilon']:.3f} max_r={r['max_radius']:.2f}: "
              f"{r['n_anchors']} anchors, avg_basin={r['avg_basin_size']:.1f}, "
              f"max_basin={r['max_basin_size']}, markov_feas={r['markov_feasible']}, "
              f"trans={r['total_transitions']}, avg_rad={r['avg_radius']:.4f}, "
              f"pred_acc={r['pred_accuracy']:.1%}")
else:
    print("\nNo sweet spot candidates found. Expanding criteria...")
    near = [r for r in results if 15 <= r["n_anchors"] <= 60 and r["markov_feasible"] >= 10]
    near.sort(key=lambda r: (-r["markov_feasible"], abs(r["n_anchors"] - 30)))
    for r in near[:10]:
        print(f"  eps={r['epsilon']:.3f} max_r={r['max_radius']:.2f}: "
              f"{r['n_anchors']} anchors, avg_basin={r['avg_basin_size']:.1f}, "
              f"max_basin={r['max_basin_size']}, markov_feas={r['markov_feasible']}, "
              f"trans={r['total_transitions']}, avg_rad={r['avg_radius']:.4f}, "
              f"pred_acc={r['pred_accuracy']:.1%}")

# Save full results
out_path = PROJECT_ROOT / "benchmark" / "results" / "epsilon_sweep.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
# Convert numpy types for JSON
for r in results:
    for k, v in r.items():
        if isinstance(v, (np.integer, np.floating)):
            r[k] = float(v)
        elif isinstance(v, np.ndarray):
            r[k] = v.tolist()
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(f"\n[SAVE] {out_path}")