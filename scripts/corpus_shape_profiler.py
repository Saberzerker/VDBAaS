#!/usr/bin/env python3
"""Corpus shape profiling: density, PCA, inter-point distances, threshold calibration.

Based on: intrinsic dimensionality estimation [Levina & Bickel, 2004];
          local density estimation via k-NN distances [Breunig et al., LOF, 2000].

For each corpus (NFCorpus, TREC-COVID):
  1. Extract all vectors (permanent + dynamic) from FAISS HNSW indices
  2. Compute k-NN density profile (k=5,10,20,50)
  3. PCA explained variance (intrinsic dimensionality)
  4. Pairwise cosine distance distribution (query-corpus gap analysis)
  5. Gate threshold calibration: what cosine threshold captures X% of relevant pairs?

Usage:
    python scripts/corpus_shape_profiler.py --collection nfcorpus
    python scripts/corpus_shape_profiler.py --collection trec-covid
    python scripts/corpus_shape_profiler.py --collection both
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import faiss
import numpy as np

# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "workloads" / "beir"
OUTPUT_DIR = PROJECT_ROOT / "benchmark" / "results" / "shape_profiles"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_vectors_from_index(index_path: str) -> np.ndarray:
    """Extract all vectors from a FAISS HNSW index via reconstruct_n."""
    idx = faiss.read_index(str(index_path))
    if idx.ntotal == 0:
        return np.zeros((0, idx.d), dtype="float32")
    vecs = idx.reconstruct_n(0, idx.ntotal)
    return np.ascontiguousarray(vecs, dtype="float32")


def load_corpus_vectors(corpus_name: str) -> np.ndarray:
    """Load permanent + dynamic vectors for a corpus."""
    corpus_dir = DATA_DIR / corpus_name
    perm_path = corpus_dir / "permanent" / "partition_0.index"
    dyn_path = corpus_dir / "dynamic" / "dynamic.index"

    vecs_list = []
    if perm_path.exists():
        v = load_vectors_from_index(str(perm_path))
        if v.shape[0] > 0:
            vecs_list.append(v)
            print(f"  Permanent: {v.shape[0]} vectors, {v.shape[1]}d")

    if dyn_path.exists():
        v = load_vectors_from_index(str(dyn_path))
        if v.shape[0] > 0:
            vecs_list.append(v)
            print(f"  Dynamic:   {v.shape[0]} vectors, {v.shape[1]}d")

    if not vecs_list:
        raise ValueError(f"No vectors found for {corpus_name}")

    all_vecs = np.vstack(vecs_list)
    print(f"  Total:     {all_vecs.shape[0]} vectors")
    return all_vecs


def load_queries(corpus_name: str) -> np.ndarray | None:
    """Try to load query embeddings from benchmark cache."""
    # Check multiple possible locations
    candidates = [
        OUTPUT_DIR / f"{corpus_name}_queries.npy",
        PROJECT_ROOT / "benchmark" / "cache" / corpus_name / "queries.npy",
        PROJECT_ROOT / "data" / "cache" / corpus_name / "queries.npy",
        PROJECT_ROOT / f"{corpus_name}_queries.npy",
    ]
    for c in candidates:
        if c.exists():
            q = np.load(str(c))
            print(f"  Queries:   {q.shape[0]} queries from {c}")
            return q

    # Try to extract from BEIR benchmark data
    print("  Queries:   not found on disk, will extract from benchmark pipeline")
    return None


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2 normalize vectors (for cosine similarity as inner product)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)  # avoid division by zero
    return vectors / norms


def compute_density_profile(
    vecs: np.ndarray, ks: list[int] = (5, 10, 20, 50)
) -> dict:
    """Compute local density via k-NN distances.

    Density = k / (volume of k-NN ball).
    For L2 in d-dim: volume ∝ r^d. We report mean/std of k-NN distances
    and derived density ratios.

    Based on: LOF density estimation [Breunig et al., 2000].
    """
    n, d = vecs.shape
    print(f"  Computing density profile (n={n}, d={d})...")

    # Normalize for cosine-based analysis
    vecs_norm = normalize(vecs)

    # Build FAISS index for fast k-NN
    index = faiss.IndexFlatIP(d)  # inner product = cosine similarity when normalized
    index.add(vecs_norm)

    results = {}
    max_k = max(ks)

    # Query all against all (k+1 because self-match is included)
    similarities, indices = index.search(vecs_norm, max_k + 1)

    # similarities[:, 0] is self (≈1.0), skip it
    for k in ks:
        # k-th neighbor similarity (excluding self)
        knn_sims = similarities[:, 1 : k + 1]  # shape (n, k)
        # Cosine distance = 1 - cosine_similarity
        knn_dists = 1.0 - knn_sims

        # Mean k-NN distance per point
        mean_dists = knn_dists.mean(axis=1)

        # Density proxy: 1 / mean_knn_distance (higher = denser neighborhood)
        # Clip to avoid division by near-zero
        density = 1.0 / np.maximum(mean_dists, 1e-10)

        results[f"k={k}"] = {
            "mean_knn_cosine_dist": float(mean_dists.mean()),
            "std_knn_cosine_dist": float(mean_dists.std()),
            "median_knn_cosine_dist": float(np.median(mean_dists)),
            "p5_knn_cosine_dist": float(np.percentile(mean_dists, 5)),
            "p95_knn_cosine_dist": float(np.percentile(mean_dists, 95)),
            "mean_density": float(density.mean()),
            "std_density": float(density.std()),
            "density_ratio_p95_p5": float(
                np.percentile(density, 95) / max(np.percentile(density, 5), 1e-10)
            ),
        }
        print(
            f"    k={k}: mean_dist={mean_dists.mean():.4f}, "
            f"median={np.median(mean_dists):.4f}, "
            f"density_ratio={results[f'k={k}']['density_ratio_p95_p5']:.1f}x"
        )

    return results


def compute_pca_analysis(vecs: np.ndarray, max_components: int = 100) -> dict:
    """PCA explained variance to estimate intrinsic dimensionality.

    Based on: eigendecomposition of covariance matrix;
              intrinsic dim = # components for 90/95/99% variance [Jolliffe, 2002].
    """
    n, d = vecs.shape
    n_components = min(max_components, d, n)
    print(f"  Computing PCA (n_components={n_components})...")

    # Center the data
    vecs_centered = vecs - vecs.mean(axis=0, keepdims=True)

    # Covariance matrix (use SVD for numerical stability)
    # For n < d, use (n x n) Gram matrix trick
    if n < d:
        # Gram matrix: X X^T (n x n)
        gram = vecs_centered @ vecs_centered.T
        eigenvalues, eigenvectors_small = np.linalg.eigh(gram)
        # Sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        # Transform back to original space
        eigenvectors = vecs_centered.T @ eigenvectors_small[:, idx]
        # Normalize
        norms = np.linalg.norm(eigenvectors, axis=0, keepdims=True)
        eigenvectors = eigenvectors / np.maximum(norms, 1e-10)
    else:
        # Direct covariance: X^T X (d x d)
        cov = (vecs_centered.T @ vecs_centered) / (n - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

    # Explained variance ratios
    total_var = eigenvalues.sum()
    if total_var <= 0:
        return {"error": "zero total variance"}
    explained_ratio = eigenvalues / total_var
    cumulative = np.cumsum(explained_ratio)

    # Find intrinsic dimensionality at various thresholds
    thresholds = [0.50, 0.80, 0.90, 0.95, 0.99]
    dims_at_threshold = {}
    for t in thresholds:
        idx_t = np.searchsorted(cumulative, t)
        dims_at_threshold[f"dim_for_{int(t*100)}pct"] = int(idx_t + 1)

    # Top-10 eigenvalues
    top_eigenvalues = eigenvalues[:10].tolist()
    top_cumulative = cumulative[:10].tolist()

    result = {
        "n_vectors": int(n),
        "original_dim": int(d),
        "top_10_eigenvalues": top_eigenvalues,
        "top_10_cumulative_variance": [float(x) for x in top_cumulative],
        **dims_at_threshold,
        "spectral_gap": float(eigenvalues[0] / max(eigenvalues[1], 1e-10)),
    }

    for t in thresholds:
        key = f"dim_for_{int(t*100)}pct"
        print(f"    {key}: {result[key]}")
    print(f"    Spectral gap (λ1/λ2): {result['spectral_gap']:.2f}")

    return result


def compute_distance_distribution(
    vecs: np.ndarray, sample_size: int = 5000
) -> dict:
    """Distribution of pairwise cosine distances.

    Samples pairs to estimate the global distance distribution.
    This calibrates what cosine similarity thresholds mean for this corpus.
    """
    n = vecs.shape[0]
    print(f"  Computing pairwise distance distribution (n={n}, sample={sample_size})...")

    vecs_norm = normalize(vecs)
    n_pairs = min(sample_size, n * (n - 1) // 2)

    # Sample random pairs
    rng = np.random.default_rng(42)
    i_indices = rng.integers(0, n, size=n_pairs)
    j_indices = rng.integers(0, n, size=n_pairs)
    # Remove self-pairs
    mask = i_indices != j_indices
    i_indices = i_indices[mask]
    j_indices = j_indices[mask]

    # Cosine similarity
    sims = np.sum(vecs_norm[i_indices] * vecs_norm[j_indices], axis=1)
    dists = 1.0 - sims

    # Percentiles of cosine similarity
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    sim_percentiles = {f"p{p}": float(np.percentile(sims, p)) for p in percentiles}

    result = {
        "n_sampled_pairs": int(len(sims)),
        "mean_cosine_sim": float(sims.mean()),
        "std_cosine_sim": float(sims.std()),
        "sim_percentiles": sim_percentiles,
        "threshold_to_capture": {},
    }

    # Gate threshold analysis: what fraction of pairs have sim > threshold?
    for threshold in [0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95]:
        frac = float((sims > threshold).mean())
        result["threshold_to_capture"][f"sim>{threshold}"] = frac
        print(f"    sim > {threshold}: {frac:.4f} ({frac*100:.1f}%)")

    return result


def compute_query_corpus_gap(
    queries: np.ndarray, corpus: np.ndarray
) -> dict:
    """Analyze query-corpus similarity distribution to calibrate gate thresholds.

    Key question: what fraction of query-corpus pairs exceed the gate threshold?
    This directly informs whether the gate is too conservative.
    """
    print(f"  Computing query-corpus gap (queries={queries.shape[0]}, corpus={corpus.shape[0]})...")

    queries_norm = normalize(queries)
    corpus_norm = normalize(corpus)

    # For each query, compute max similarity to corpus (top-1)
    index = faiss.IndexFlatIP(corpus_norm.shape[1])
    index.add(corpus_norm)

    # Top-10 similarities per query
    top_sims, top_ids = index.search(queries_norm, 10)

    result = {
        "top1_sim": {
            "mean": float(top_sims[:, 0].mean()),
            "std": float(top_sims[:, 0].std()),
            "median": float(np.median(top_sims[:, 0])),
            "p5": float(np.percentile(top_sims[:, 0], 5)),
            "p95": float(np.percentile(top_sims[:, 0], 95)),
        },
        "top10_sim": {
            "mean": float(top_sims.mean()),
            "std": float(top_sims.std()),
            "median": float(np.median(top_sims)),
        },
        "gate_threshold_analysis": {},
    }

    print(f"    Top-1 sim: mean={result['top1_sim']['mean']:.4f}, "
          f"p5={result['top1_sim']['p5']:.4f}, p95={result['top1_sim']['p95']:.4f}")

    # Gate threshold analysis: what % of queries have top-1 sim > threshold?
    for threshold in [0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95]:
        frac_top1 = float((top_sims[:, 0] > threshold).mean())
        frac_top10 = float((top_sims > threshold).mean())
        result["gate_threshold_analysis"][f"gate={threshold}"] = {
            "pct_queries_with_top1_above": frac_top1,
            "pct_top10_above": frac_top10,
        }
        print(
            f"    Gate {threshold}: {frac_top1*100:.1f}% queries have top-1 above, "
            f"{frac_top10*100:.1f}% of top-10 above"
        )

    return result


def profile_corpus(corpus_name: str) -> dict:
    """Full shape profile for one corpus."""
    print(f"\n{'='*60}")
    print(f"Profiling: {corpus_name}")
    print(f"{'='*60}")

    t0 = time.time()
    profile = {"corpus": corpus_name}

    # Load vectors
    print("Loading vectors...")
    vecs = load_corpus_vectors(corpus_name)
    profile["n_vectors"] = int(vecs.shape[0])
    profile["dim"] = int(vecs.shape[1])

    # 1. Density profile
    print("\n[1/4] Density profile...")
    profile["density"] = compute_density_profile(vecs)

    # 2. PCA analysis
    print("\n[2/4] PCA analysis...")
    profile["pca"] = compute_pca_analysis(vecs)

    # 3. Pairwise distance distribution
    print("\n[3/4] Pairwise distance distribution...")
    profile["distance_distribution"] = compute_distance_distribution(vecs)

    # 4. Query-corpus gap (if queries available)
    print("\n[4/4] Query-corpus gap...")
    queries = load_queries(corpus_name)
    if queries is not None:
        profile["query_corpus_gap"] = compute_query_corpus_gap(queries, vecs)
    else:
        profile["query_corpus_gap"] = None
        print("  Skipped (no query embeddings found)")

    elapsed = time.time() - t0
    profile["profiling_time_seconds"] = round(elapsed, 1)
    print(f"\nTotal time: {elapsed:.1f}s")

    # Save
    out_path = OUTPUT_DIR / f"{corpus_name}_profile.json"
    with open(out_path, "w") as f:
        json.dump(profile, f, indent=2, default=str)
    print(f"Saved to {out_path}")

    return profile


def main():
    parser = argparse.ArgumentParser(description="Corpus shape profiling")
    parser.add_argument(
        "--collection",
        choices=["nfcorpus", "trec-covid", "both"],
        default="both",
        help="Which corpus to profile",
    )
    args = parser.parse_args()

    collections = (
        ["nfcorpus", "trec-covid"]
        if args.collection == "both"
        else [args.collection]
    )

    results = {}
    for name in collections:
        results[name] = profile_corpus(name)

    # Comparative summary
    print(f"\n{'='*60}")
    print("COMPARATIVE SUMMARY")
    print(f"{'='*60}")
    for name in collections:
        r = results[name]
        pca = r.get("pca", {})
        density = r.get("density", {}).get("k=10", {})
        dist = r.get("distance_distribution", {})
        print(f"\n{name}:")
        print(f"  Vectors: {r['n_vectors']}, Dim: {r['dim']}")
        print(f"  Intrinsic dim (90% var): {pca.get('dim_for_90pct', 'N/A')}")
        print(f"  Spectral gap: {pca.get('spectral_gap', 'N/A')}")
        print(f"  Mean k=10 dist: {density.get('mean_knn_cosine_dist', 'N/A')}")
        print(f"  Density ratio P95/P5: {density.get('density_ratio_p95_p5', 'N/A')}")
        if dist.get("threshold_to_capture"):
            t90 = dist["threshold_to_capture"].get("sim>0.90", "N/A")
            print(f"  % pairs sim>0.90: {t90}")

    print("\nDone.")


if __name__ == "__main__":
    main()
