#!/usr/bin/env python
"""Analyze query-space distance distribution for NFCorpus.
Goal: find epsilon that produces ~20-50 anchors for 323 queries.

DO NOT change any code. Just compute and report.
"""
import sys, json
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load query embeddings via the benchmark's data loader
from benchmark.benchmark import HybridVDBBenchmark

manifest = str(PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus" / "queries_manifest.jsonl")
bench = HybridVDBBenchmark(
    test_mode="full",
    manifest_file=manifest,
    top_k=5,
    variant="parallel_hybrid",
    collection_name="hybrid_vdb_beir_nfcorpus",
)
bench.initialize_vdb_system()
qids, qtexts, qembs, qtypes, eids, qmeta = bench.get_queries()

Q = np.array(qembs, dtype="float32")
# Normalize
norms = np.linalg.norm(Q, axis=1, keepdims=True)
Q = Q / np.maximum(norms, 1e-10)

n = Q.shape[0]
print(f"Query vectors: {n}, dim: {Q.shape[1]}")

# 1. Pairwise cosine distances
print("\n===== PAIRWISE COSINE DISTANCES (query-query) =====")
from sklearn.metrics.pairwise import cosine_similarity
sim_matrix = cosine_similarity(Q)
dist_matrix = 1.0 - sim_matrix
upper_tri = dist_matrix[np.triu_indices(n, k=1)]

print(f"Mean distance:    {upper_tri.mean():.4f}")
print(f"P10:              {np.percentile(upper_tri, 10):.4f}")
print(f"P25:              {np.percentile(upper_tri, 25):.4f}")
print(f"P50 (median):     {np.percentile(upper_tri, 50):.4f}")
print(f"P75:              {np.percentile(upper_tri, 75):.4f}")
print(f"P90:              {np.percentile(upper_tri, 90):.4f}")
print(f"P95:              {np.percentile(upper_tri, 95):.4f}")
print(f"Min:              {upper_tri.min():.4f}")
print(f"Max:              {upper_tri.max():.4f}")

# 2. k-NN distances within query space
from sklearn.neighbors import NearestNeighbors
for k in [1, 3, 5, 10]:
    nn = NearestNeighbors(n_neighbors=k+1, metric="cosine").fit(Q)
    dists, _ = nn.kneighbors(Q)
    knn_dists = dists[:, 1:]
    print(f"\n{k}-NN distances (query space):")
    print(f"  Mean:   {knn_dists.mean():.4f}")
    print(f"  P25:    {np.percentile(knn_dists, 25):.4f}")
    print(f"  P50:    {np.percentile(knn_dists, 50):.4f}")
    print(f"  P75:    {np.percentile(knn_dists, 75):.4f}")
    print(f"  P90:    {np.percentile(knn_dists, 90):.4f}")

# 3. k-means clustering
from sklearn.cluster import KMeans
print("\n===== K-MEANS INERTIA (query space) =====")
inertias = []
for k in [5, 10, 15, 20, 25, 30, 40, 50]:
    km = KMeans(n_clusters=k, random_state=42, n_init=10, max_iter=300)
    km.fit(Q)
    inertias.append((k, km.inertia_))
    print(f"  k={k:3d}: inertia={km.inertia_:.2f}")

print("\nInertia drops:")
for i in range(1, len(inertias)):
    k_prev, i_prev = inertias[i-1]
    k_curr, i_curr = inertias[i]
    drop = i_prev - i_curr
    print(f"  k={k_prev}->{k_curr}: drop={drop:.2f} ({drop/i_prev*100:.1f}%)")

# 4. Simulated anchor absorption at different epsilon values
print("\n===== SIMULATED ANCHOR COUNTS AT DIFFERENT EPSILONS =====")
print("(Greedy absorption: absorb if within epsilon of existing centroid, else create new)")
print(f"{'epsilon':>8} {'anchors':>8} {'avg_q/anc':>12} {'max_q/anc':>12} {'avg_radius':>12} {'med_radius':>12}")

for eps in [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.15, 0.20, 0.25]:
    anchors = []
    for q in Q:
        matched = False
        for idx, (centroid, count, max_rad) in enumerate(anchors):
            dist = 1.0 - np.dot(q, centroid)
            if dist <= eps:
                new_count = count + 1
                new_centroid = (count / new_count) * centroid + (1.0 / new_count) * q
                norm = np.linalg.norm(new_centroid)
                if norm > 0:
                    new_centroid = new_centroid / norm
                new_max_rad = max(max_rad, dist)
                anchors[idx] = (new_centroid, new_count, new_max_rad)
                matched = True
                break
        if not matched:
            anchors.append((q.copy(), 1, 0.0))
    
    n_anchors = len(anchors)
    counts = [a[1] for a in anchors]
    radii = [a[2] for a in anchors]
    avg_q = np.mean(counts) if counts else 0
    max_q = np.max(counts) if counts else 0
    avg_r = np.mean(radii) if radii else 0
    med_r = np.median(radii) if radii else 0
    print(f"{eps:>8.3f} {n_anchors:>8d} {avg_q:>12.1f} {max_q:>12d} {avg_r:>12.4f} {med_r:>12.4f}")

# 5. Current values for comparison
print("\n===== CURRENT CORPUS-ADAPTIVE VALUES =====")
print("epsilon (p75 T1 k-NN dist): 0.1524")
print("max_radius (p95 query-T1 dist): 0.2550")
print("prediction_threshold (p25 query-T1 sim, floor=0.70): 0.7729")
print()
print("PROBLEM: epsilon=0.1524 is p75 of T1-internal distances.")
print("T1 vectors are density-medoid seeded — intentionally clustered.")
print("Query space is much wider. Need query-space-calibrated epsilon.")

bench.router.shutdown()