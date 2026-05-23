#!/usr/bin/env python3
"""
Smart seeding: embed each corpus ONCE, upload to all 6 clusters.

Caches embeddings to disk so re-seeding skips embedding entirely.
Embeds with intfloat/e5-base-v2 (768d), then upserts to each cluster.

Usage:
    python scripts/seed_smart.py                          # seed all collections on all clusters
    python scripts/seed_smart.py --collections nfcorpus scifact  # seed specific collections
    python scripts/seed_smart.py --clusters 1             # seed only cluster-1
    python scripts/seed_smart.py --force-embed            # re-embed even if cache exists
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

PROJECT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT))
from src.qdrant_ids import to_qdrant_point_id

EMBEDDING_MODEL = "intfloat/e5-base-v2"
EMBEDDING_DIM = 768
BATCH_SIZE = 200
CACHE_DIR = PROJECT / "benchmark" / "workloads" / ".embed_cache"

# ─── Cluster definitions ───────────────────────────────────────────────────────
CLUSTERS = [
    {"id": "cluster-1", "name": "Saberzerker",
     "url": "https://6745991f-e95e-4e07-8dfe-87acb7305012.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZmMwZTc4NTEtZmUxYi00NGU5LWJhZjQtNTYwZWM0M2Q3MWQ0In0.FcldBhadRIChav4kskFGJYUaMOHlSJInTYJ6e_nfwms"},
    {"id": "cluster-2", "name": "makarand0211",
     "url": "https://c31bd572-4233-4447-a0f8-bf2b2b879258.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6Y2NkNzkzNzItNTEwYy00ZGQ5LWI4OGItOTZjMzE3OTkyOTczIn0.V2iQIGEAouaW-Z5sg8pCO0vl2bBMvgxv_VDMWWAA0es"},
    {"id": "cluster-3", "name": "6091mak",
     "url": "https://6a98c5fa-388d-4807-b967-a7db97f9e31e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ODhiMmU2NzQtOWJhMy00NTQ5LWI5NjgtNzZiZTQzN2YyNDY5In0.NXuumo13SuEEoo_ISZ61PtHBDZL6lJcT6OWYvGSPi2c"},
    {"id": "cluster-4", "name": "PES1202201299",
     "url": "https://4ecdc2ff-ba3a-46cf-b8a4-59efcb589ab3.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NTdmYWE4YTgtMDFkYy00NWNmLWEwOTQtMTA1ZjI3MDM3ZGVjIn0.44ZpuKeF7Fw63zmWVfMilYl2j1kJDNA3GHHgZC17Tg8"},
    {"id": "cluster-5", "name": "roithisyear",
     "url": "https://191f45e7-f706-416d-b0b6-d7cd1ac88ecb.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6ZDZjNjUxYjMtNGVjOC00ZGQzLTg1ZjUtYWIxZDRhZjIyMGMwIn0.XaUb6nsacv9HBLvDhzzYN7XFhWfO5aMBx7De8p9p4lc"},
    {"id": "cluster-6", "name": "spammak",
     "url": "https://f1343199-5b6d-4d58-bd0e-64e6ca2aa76e.australia-southeast1-0.gcp.cloud.qdrant.io:6333",
     "key": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NjdjZDJiNjYtY2Q0Mi00YzQ4LTkyYjQtMjU2YzhjZTU0MWY2In0.kZ7OPMDkZofAYYlQgXlhUbH95FySZ_46Ey8h0LdnURc"},
]

# ─── Collection definitions ──────────────────────────────────────────────────────
COLLECTIONS = {
    "nfcorpus": {
        "name": "hybrid_vdb_beir_nfcorpus",
        "corpus": "benchmark/workloads/beir/nfcorpus/corpus.jsonl",
    },
    "scifact": {
        "name": "hybrid_vdb_beir_scifact",
        "corpus": "benchmark/workloads/beir/scifact/corpus.jsonl",
    },
    "qrecc": {
        "name": "hybrid_vdb_qrecc",
        "corpus": "benchmark/workloads/qrecc/corpus.jsonl",
    },
    "trec-covid": {
        "name": "hybrid_vdb_beir_trec-covid",
        "corpus": "benchmark/workloads/beir/trec-covid/corpus.jsonl",
    },
}


def load_corpus(corpus_path: Path) -> list:
    """Load corpus.jsonl into list of (point_id, text, payload) tuples."""
    records = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            doc_id = rec.get("doc_id") or rec.get("_id")
            text = rec.get("text")
            if doc_id is None or text is None:
                raise ValueError(f"Line {line_num}: missing doc_id/_id or text")
            title = str(rec.get("title", ""))
            point_id = to_qdrant_point_id(doc_id)
            payload = {
                "doc_id": str(doc_id),
                "title": title,
                "text_preview": str(text)[:200],
                "source": str(rec.get("source", "jsonl_corpus")),
            }
            records.append((point_id, str(text), payload))
    return records


def embed_corpus(records: list, embedder, cache_path: Path, force: bool = False):
    """Embed corpus and cache to disk. Returns list of (point_id, vector, payload)."""
    import numpy as np

    if cache_path.exists() and not force:
        print(f"  [CACHE] Loading cached embeddings from {cache_path}")
        data = np.load(cache_path, allow_pickle=True).item()
        print(f"  [CACHE] Loaded {len(data['ids']):,} cached embeddings")
        return list(zip(data["ids"], data["vectors"], data["payloads"]))

    print(f"  [EMBED] Encoding {len(records):,} documents with {EMBEDDING_MODEL}...")
    texts = [f"passage: {text}" for _, text, _ in records]
    vectors = embedder.encode(
        texts,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    ids = [pid for pid, _, _ in records]
    payloads = [p for _, _, p in records]

    # Cache to disk
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        ids=ids,
        vectors=vectors,
        payloads=payloads,
    )
    print(f"  [CACHE] Saved embeddings to {cache_path}")

    return list(zip(ids, vectors.tolist(), payloads))


def seed_collection_to_cluster(
    client: QdrantClient,
    collection_name: str,
    points: list,
    cluster_name: str,
    skip_existing: bool = True,
) -> dict:
    """Upload pre-embedded points to a single cluster."""
    start = time.time()

    # Create collection if needed
    try:
        client.get_collection(collection_name)
        print(f"  [{cluster_name}] Collection '{collection_name}' exists")
    except Exception:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        print(f"  [{cluster_name}] Created collection '{collection_name}'")

    # Check existing points if skip_existing
    existing_ids = set()
    if skip_existing:
        offset = None
        while True:
            records_batch, offset = client.scroll(
                collection_name=collection_name,
                limit=1000,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            for pt in records_batch:
                existing_ids.add(pt.id)
            if offset is None:
                break
        if existing_ids:
            print(f"  [{cluster_name}] Found {len(existing_ids):,} existing points")

    # Upload in batches
    uploaded = 0
    skipped = 0
    batch = []

    for point_id, vector, payload in points:
        if skip_existing and point_id in existing_ids:
            skipped += 1
            continue

        batch.append(
            PointStruct(id=point_id, vector=vector, payload=payload)
        )

        if len(batch) >= BATCH_SIZE:
            client.upsert(collection_name=collection_name, points=batch)
            uploaded += len(batch)
            batch = []

    if batch:
        client.upsert(collection_name=collection_name, points=batch)
        uploaded += len(batch)

    elapsed = time.time() - start

    # Verify
    info = client.get_collection(collection_name)
    total = getattr(info, "points_count", 0) or getattr(info, "vectors_count", 0)

    print(f"  [{cluster_name}] {collection_name}: uploaded={uploaded:,}, skipped={skipped:,}, "
          f"total={total:,}, time={elapsed:.0f}s")

    return {
        "cluster": cluster_name,
        "collection": collection_name,
        "uploaded": uploaded,
        "skipped": skipped,
        "total_points": total,
        "elapsed_s": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description="Smart seed: embed once, upload to all clusters")
    parser.add_argument("--collections", nargs="+",
                        default=["nfcorpus", "scifact", "qrecc", "trec-covid"],
                        help="Which collections to seed")
    parser.add_argument("--clusters", type=int, default=6,
                        help="Number of clusters to seed (1-6)")
    parser.add_argument("--force-embed", action="store_true",
                        help="Re-embed even if cache exists")
    parser.add_argument("--no-skip-existing", action="store_true",
                        help="Re-upload all points (overwrite)")
    args = parser.parse_args()

    clusters = CLUSTERS[:args.clusters]
    skip_existing = not args.no_skip_existing

    print("=" * 70)
    print("SMART SEED: Embed once, upload to all clusters")
    print("=" * 70)
    print(f"Collections:  {args.collections}")
    print(f"Clusters:      {len(clusters)}")
    print(f"Skip existing:  {skip_existing}")
    print(f"Force embed:   {args.force_embed}")
    print()

    # Load embedding model ONCE
    print("[MODEL] Loading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    print(f"[MODEL] Loaded {EMBEDDING_MODEL}")

    all_results = []

    for coll_short, coll_info in COLLECTIONS.items():
        if coll_short not in args.collections:
            continue

        collection_name = coll_info["name"]
        corpus_path = PROJECT / coll_info["corpus"]
        cache_path = CACHE_DIR / f"{coll_short}_e5-base-v2.npz"

        print(f"\n{'='*70}")
        print(f"COLLECTION: {collection_name}")
        print(f"Corpus: {corpus_path}")
        print(f"{'='*70}")

        # Step 1: Load corpus
        print("[1/3] Loading corpus...")
        records = load_corpus(corpus_path)
        print(f"  Loaded {len(records):,} documents")

        # Step 2: Embed (or load from cache)
        print("[2/3] Embedding...")
        points = embed_corpus(records, embedder, cache_path, force=args.force_embed)
        print(f"  {len(points):,} points ready")

        # Step 3: Upload to all clusters
        print(f"[3/3] Uploading to {len(clusters)} clusters...")
        for cluster in clusters:
            client = QdrantClient(
                url=cluster["url"],
                api_key=cluster["key"],
                timeout=120,
            )
            result = seed_collection_to_cluster(
                client, collection_name, points,
                cluster_name=cluster["name"],
                skip_existing=skip_existing,
            )
            all_results.append(result)

    # Summary
    print(f"\n{'='*70}")
    print("SEED SUMMARY")
    print(f"{'='*70}")
    for r in all_results:
        print(f"  {r['cluster']:20s} / {r['collection']:35s} "
              f"uploaded={r['uploaded']:>6,} skipped={r['skipped']:>6,} "
              f"total={r['total_points']:>6,} ({r['elapsed_s']:.0f}s)")

    print("\nDone.")


if __name__ == "__main__":
    main()