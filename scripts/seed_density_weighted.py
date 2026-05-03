#!/usr/bin/env python3
"""Density-weighted medoid seeding for Tier 1.

Improves upon k-means centroid seeding by:
1. Computing per-vector density from k-NN distances
2. Computing query alignment scores (how often this region is queried)
3. Selecting medoids weighted by density × query_alignment

Based on: medoid-based representative selection [Kaufman & Rousseeuw, 1990];
          density-biased sampling [Simhadri et al., ANNTrends, 2022].

Key difference from k-means: k-means picks centroids uniformly across the space.
This method biases toward regions that are both dense AND frequently queried.

Usage:
    python scripts/seed_density_weighted.py --workload-dir benchmark/workloads/beir/nfcorpus
    python scripts/seed_density_weighted.py --workload-dir benchmark/workloads/beir/trec-covid
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

import os

from benchmark.benchmark_config import config as benchmark_config
from benchmark.workload_utils import (
    derive_collection_name,
    derive_local_data_dirs,
    resolve_workload_dir,
)
from src.qdrant_ids import external_doc_id

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2 normalize for cosine similarity as inner product."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    return vectors / norms


def compute_density_scores(vectors_norm: np.ndarray, k: int = 10) -> np.ndarray:
    """Compute density score per vector: 1 / mean_knn_distance.

    Higher score = denser neighborhood = more central to a cluster.
    Based on: LOF density estimation [Breunig et al., 2000].
    """
    n, d = vectors_norm.shape
    index = faiss.IndexFlatIP(d)
    index.add(vectors_norm)

    # k+1 because self-match is included at rank 0
    sims, _ = index.search(vectors_norm, k + 1)
    # Skip self (column 0), compute mean cosine distance
    knn_dists = 1.0 - sims[:, 1:]  # (n, k)
    mean_dists = knn_dists.mean(axis=1)

    # Density = 1 / mean_distance (higher = denser)
    density = 1.0 / np.maximum(mean_dists, 1e-10)
    return density


def compute_query_alignment(
    vectors_norm: np.ndarray,
    queries_norm: np.ndarray,
    top_k: int = 20,
) -> np.ndarray:
    """Compute query alignment score per corpus vector.

    For each query, find top-k corpus vectors. Each hit increments that
    corpus vector's alignment score. This measures how often a corpus
    region is relevant to queries.

    Returns: alignment scores (n_vectors,), non-negative.
    """
    n, d = vectors_norm.shape
    index = faiss.IndexFlatIP(d)
    index.add(vectors_norm)

    # Find top-k corpus vectors for each query
    sims, indices = index.search(queries_norm, top_k)

    # Accumulate alignment scores
    alignment = np.zeros(n, dtype="float32")
    for query_idx in range(queries_norm.shape[0]):
        for rank, corpus_idx in enumerate(indices[query_idx]):
            if corpus_idx >= 0 and corpus_idx < n:
                # Weight by rank (closer = more important)
                alignment[corpus_idx] += 1.0 / (rank + 1)

    return alignment


def select_medoids(
    vectors_norm: np.ndarray,
    scores: np.ndarray,
    k: int,
    min_distance: float = 0.05,
) -> list[int]:
    """Greedy medoid selection weighted by score.

    Picks the highest-scored vector, then picks the next highest-scored
    vector that is at least min_distance cosine distance from all
    previously selected vectors. This ensures coverage while preferring
    high-score regions.

    Based on: greedy facility location [Hochbaum, 1997];
              farthest-first traversal with priority [Gonzalez, 1985].
    """
    n = vectors_norm.shape[0]
    selected = []
    selected_vecs = []

    # Sort by score descending
    order = np.argsort(-scores)

    for idx in order:
        if len(selected) >= k:
            break

        vec = vectors_norm[idx]

        # Check minimum distance to all selected vectors
        if selected_vecs:
            # Cosine distance = 1 - cosine_similarity (both normalized)
            dists = 1.0 - np.array([np.dot(vec, sv) for sv in selected_vecs])
            if dists.min() < min_distance:
                continue  # Too close to an already-selected medoid

        selected.append(int(idx))
        selected_vecs.append(vec)

    # If greedy didn't fill quota (too restrictive), relax min_distance
    if len(selected) < k:
        remaining = [i for i in order if i not in set(selected)]
        for idx in remaining:
            if len(selected) >= k:
                break
            selected.append(int(idx))

    return selected


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed Tier 1 using density-weighted medoid selection."
    )
    parser.add_argument("--workload-dir", type=str, required=True)
    parser.add_argument("--collection-name", type=str, default=None)
    parser.add_argument("--permanent-dir", type=str, default=None)
    parser.add_argument("--tier1-size", type=int, default=None)
    parser.add_argument("--density-k", type=int, default=10,
                       help="k-NN neighborhood size for density estimation.")
    parser.add_argument("--query-alignment-top-k", type=int, default=20,
                       help="Top-k corpus vectors per query for alignment scoring.")
    parser.add_argument("--min-medoid-distance", type=float, default=0.05,
                       help="Minimum cosine distance between selected medoids.")
    parser.add_argument("--density-weight", type=float, default=0.3,
                       help="Weight for density score (0-1). Rest goes to query alignment.")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    resolved = resolve_workload_dir(workload_dir=args.workload_dir)
    if args.collection_name:
        collection_name = args.collection_name
    elif resolved:
        collection_name = derive_collection_name(resolved)
    else:
        collection_name = os.getenv("QDRANT_COLLECTION", "pubmed_qa_full")

    if args.permanent_dir:
        permanent_dir = Path(args.permanent_dir).expanduser().resolve()
    elif resolved:
        permanent_dir, _ = derive_local_data_dirs(resolved)
    else:
        permanent_dir = Path(os.getenv("PERMANENT_DIR", "./data/permanent"))

    # Compute tier1_size
    if args.tier1_size is not None:
        tier1_size = args.tier1_size
    elif resolved:
        metadata_path = resolved / "metadata.json"
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as f:
                workload_meta = json.load(f)
            corpus_count = int(workload_meta.get("corpus_count", 0))
            tier1_size = max(10, int(corpus_count * benchmark_config.TIER1_PERCENT))
        else:
            tier1_size = 36
    else:
        tier1_size = 36

    print("=" * 70)
    print("SEEDING TIER 1 — DENSITY-WEIGHTED MEDOID SELECTION")
    print("=" * 70)
    print(f"Collection:           {collection_name}")
    print(f"Target:               {permanent_dir}")
    print(f"Tier 1 size:          {tier1_size}")
    print(f"Density k:            {args.density_k}")
    print(f"Query alignment k:    {args.query_alignment_top_k}")
    print(f"Min medoid distance:  {args.min_medoid_distance}")
    print(f"Density weight:       {args.density_weight}")
    print("=" * 70)

    permanent_dir.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Fetch ALL vectors from cloud ──
    print("\n[1/5] Connecting to Qdrant Cloud...")
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    info = client.get_collection(collection_name)
    points_count = getattr(info, "vectors_count", None) or getattr(info, "points_count", 0)
    print(f"  Cloud has {points_count:,} vectors")

    print(f"\n[2/5] Fetching ALL {points_count:,} vectors from cloud...")
    all_vectors, all_ids, all_payloads = [], [], []
    offset = None
    max_retries = 3
    with tqdm(total=points_count, desc="Fetching") as pbar:
        while len(all_vectors) < points_count:
            for retry in range(max_retries):
                try:
                    results, offset = client.scroll(
                        collection_name=collection_name,
                        limit=args.batch_size,
                        offset=offset,
                        with_vectors=True,
                        with_payload=True,
                    )
                    break  # success
                except Exception as e:
                    if retry < max_retries - 1:
                        import time as _time
                        wait_s = 10 * (retry + 1)
                        print(f"\n  [RETRY {retry+1}/{max_retries}] scroll failed: {e}, waiting {wait_s}s...")
                        _time.sleep(wait_s)
                    else:
                        raise
            if not results:
                break
            for point in results:
                all_vectors.append(np.array(point.vector, dtype="float32"))
                payload = point.payload or {}
                all_ids.append(external_doc_id(point.id, payload))
                all_payloads.append(payload)
                pbar.update(1)
            if offset is None:
                break

    vectors_array = np.vstack(all_vectors).astype("float32")
    n, dim = vectors_array.shape
    print(f"  Fetched {n:,} vectors, dim={dim}")

    # ── Step 2: Load query embeddings ──
    print(f"\n[3/5] Computing density and query alignment scores...")

    # Try to load cached queries
    query_cache = (
        PROJECT_ROOT / "benchmark" / "results" / "shape_profiles"
        / f"{collection_name.split('_')[-1]}_queries.npy"
    )
    # Also try by parsing collection name
    corpus_name = collection_name.replace("hybrid_vdb_beir_", "").replace("_", "-")
    if not query_cache.exists():
        query_cache = (
            PROJECT_ROOT / "benchmark" / "results" / "shape_profiles"
            / f"{corpus_name}_queries.npy"
        )

    queries_norm = None
    if query_cache.exists():
        queries = np.load(str(query_cache))
        queries_norm = normalize(queries)
        print(f"  Loaded {queries.shape[0]} cached queries from {query_cache}")
    else:
        print(f"  No cached queries found at {query_cache}")
        print("  Running with density-only scoring (no query alignment)")

    # Normalize corpus vectors
    vectors_norm = normalize(vectors_array)

    # ── Step 3: Compute scores ──
    print(f"  Computing density scores (k={args.density_k})...")
    density = compute_density_scores(vectors_norm, k=args.density_k)
    # Normalize to [0, 1]
    density_norm = (density - density.min()) / max(density.max() - density.min(), 1e-10)

    alignment_norm = np.zeros(n, dtype="float32")
    if queries_norm is not None:
        print(f"  Computing query alignment scores (top_k={args.query_alignment_top_k})...")
        alignment = compute_query_alignment(
            vectors_norm, queries_norm, top_k=args.query_alignment_top_k
        )
        if alignment.max() > 0:
            alignment_norm = alignment / max(alignment.max(), 1e-10)

    # Combined score: density_weight * density + (1 - density_weight) * alignment
    scores = args.density_weight * density_norm + (1 - args.density_weight) * alignment_norm
    print(f"  Score range: [{scores.min():.4f}, {scores.max():.4f}]")
    print(f"  Score mean:  {scores.mean():.4f}")

    # ── Step 4: Greedy medoid selection ──
    print(f"\n[4/5] Selecting {tier1_size} medoids (greedy, min_dist={args.min_medoid_distance})...")
    t0 = time.time()
    medoid_indices = select_medoids(
        vectors_norm, scores, k=tier1_size,
        min_distance=args.min_medoid_distance,
    )
    elapsed = time.time() - t0
    print(f"  Selected {len(medoid_indices)} medoids in {elapsed:.1f}s")

    # ── Step 5: Build FAISS HNSW index ──
    print(f"\n[5/5] Building Tier 1 FAISS HNSW index...")
    tier1_vectors = vectors_array[medoid_indices].astype("float32")
    tier1_ids = [all_ids[i] for i in medoid_indices]
    tier1_payloads = [all_payloads[i] for i in medoid_indices]

    index = faiss.IndexHNSWFlat(dim, 16)
    index.hnsw.efConstruction = 200
    index.add(tier1_vectors)
    print(f"  Created HNSW index with {index.ntotal:,} vectors")

    index_file = permanent_dir / "partition_0.index"
    faiss.write_index(index, str(index_file))
    print(f"  Index: {index_file}")

    # Build metadata
    metadata = {}
    for local_idx, (doc_id, payload) in enumerate(zip(tier1_ids, tier1_payloads)):
        preview = str(
            payload.get("question")
            or payload.get("text_preview")
            or payload.get("title")
            or ""
        )[:100]
        metadata[doc_id] = {
            "cloud_id": all_ids[local_idx],
            "preview": preview,
            "local_idx": local_idx,
            "partition_file": str((permanent_dir / "partition_0.index").resolve()),
            "seed_method": "density_weighted_medoid",
            "density_score": float(density_norm[medoid_indices[local_idx]]),
            "alignment_score": float(alignment_norm[medoid_indices[local_idx]]),
            "combined_score": float(scores[medoid_indices[local_idx]]),
        }

    metadata_file = permanent_dir / "metadata.json"
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # Save seeding info
    seed_info = {
        "method": "density_weighted_medoid",
        "k": tier1_size,
        "density_k": args.density_k,
        "query_alignment_top_k": args.query_alignment_top_k,
        "min_medoid_distance": args.min_medoid_distance,
        "density_weight": args.density_weight,
        "corpus_size": n,
        "dimension": dim,
        "has_query_alignment": queries_norm is not None,
        "n_queries": int(queries_norm.shape[0]) if queries_norm is not None else 0,
        "unique_vectors_used": len(set(medoid_indices)),
        "score_stats": {
            "density_mean": float(density_norm.mean()),
            "alignment_mean": float(alignment_norm.mean()),
            "combined_mean": float(scores.mean()),
            "selected_combined_mean": float(scores[medoid_indices].mean()),
            "selected_combined_std": float(scores[medoid_indices].std()),
        },
        "timestamp": time.time(),
    }
    info_file = permanent_dir / "kmeans_info.json"
    with open(info_file, "w", encoding="utf-8") as f:
        json.dump(seed_info, f, indent=2)

    size_mb = (len(medoid_indices) * dim * 4 * 2) / (1024**2)
    print(f"\n  Tier 1 size: ~{size_mb:.1f} MB")
    print(f"  Vectors: {len(medoid_indices)}")
    print(f"  Method: density-weighted medoid")
    print(f"  Selected score mean: {scores[medoid_indices].mean():.4f} (corpus mean: {scores.mean():.4f})")

    print("\n" + "=" * 70)
    print("TIER 1 SEEDED (DENSITY-WEIGHTED MEDOID)")
    print("=" * 70)


if __name__ == "__main__":
    main()
