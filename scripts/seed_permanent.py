# scripts/seed_permanent.py

"""
Seed the local Tier 1 permanent layer from a Qdrant collection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from tqdm import tqdm

# Setup
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from benchmark.workload_utils import (
    derive_collection_name,
    derive_local_data_dirs,
    resolve_workload_dir,
)
from src.qdrant_ids import external_doc_id

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
DEFAULT_QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "pubmed_qa_full")
DEFAULT_PERMANENT_DIR = Path(os.getenv("PERMANENT_DIR", "./data/permanent"))
DEFAULT_TIER1_SIZE = int(os.getenv("TIER1_SIZE", "300"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed the local permanent layer from a Qdrant collection."
    )
    parser.add_argument(
        "--workload-dir",
        type=str,
        help="Optional workload directory for per-workload collection and local paths.",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        help="Optional Qdrant collection override.",
    )
    parser.add_argument(
        "--permanent-dir",
        type=str,
        help="Optional permanent layer output directory.",
    )
    parser.add_argument(
        "--tier1-size",
        type=int,
        default=DEFAULT_TIER1_SIZE,
        help="Number of vectors to copy locally.",
    )
    args = parser.parse_args()

    resolved_workload_dir = resolve_workload_dir(workload_dir=args.workload_dir)
    if args.collection_name:
        collection_name = args.collection_name
    elif resolved_workload_dir:
        collection_name = derive_collection_name(resolved_workload_dir)
    else:
        collection_name = DEFAULT_QDRANT_COLLECTION

    if args.permanent_dir:
        permanent_dir = Path(args.permanent_dir).expanduser().resolve()
    elif resolved_workload_dir:
        permanent_dir, _dynamic_dir = derive_local_data_dirs(resolved_workload_dir)
    else:
        permanent_dir = DEFAULT_PERMANENT_DIR

    tier1_size = args.tier1_size

    print("=" * 70)
    print("SEEDING LOCAL TIER 1 (PERMANENT LAYER)")
    print("=" * 70)
    print(f"Collection: {collection_name}")
    print(f"Target: {permanent_dir}")
    print(f"Vectors: {tier1_size:,}")
    print("=" * 70)

    permanent_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/4] Connecting to Qdrant Cloud...")
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    info = client.get_collection(collection_name)
    points_count = getattr(info, "vectors_count", None) or getattr(
        info, "points_count", 0
    )
    print(f"? Cloud has {points_count:,} vectors")

    if resolved_workload_dir:
        metadata_path = resolved_workload_dir / "metadata.json"
        if metadata_path.exists():
            workload_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            expected_corpus_count = int(workload_metadata.get("corpus_count", 0) or 0)
            if expected_corpus_count and points_count < expected_corpus_count:
                raise ValueError(
                    f"Cloud collection '{collection_name}' is incomplete: "
                    f"{points_count:,}/{expected_corpus_count:,} documents uploaded. "
                    "Rerun seed_cloud.py and wait for the upload to finish before seeding Tier 1."
                )

    if points_count == 0:
        print("Cloud is empty. Run seed_cloud.py first.")
        return

    print(f"\n[2/4] Fetching {tier1_size:,} vectors...")
    vectors: list[np.ndarray] = []
    metadata: dict[str, dict[str, object]] = {}
    offset = None
    batch_size = 100

    with tqdm(total=tier1_size, desc="Fetching") as pbar:
        while len(vectors) < tier1_size:
            results, offset = client.scroll(
                collection_name=collection_name,
                limit=batch_size,
                offset=offset,
                with_vectors=True,
            )

            if not results:
                break

            for point in results:
                if len(vectors) >= tier1_size:
                    break

                vectors.append(np.array(point.vector, dtype="float32"))
                payload = point.payload or {}
                permanent_id = external_doc_id(point.id, payload)
                preview = str(
                    payload.get("question")
                    or payload.get("text_preview")
                    or payload.get("title")
                    or ""
                )[:100]
                metadata[permanent_id] = {
                    "cloud_id": point.id,
                    "preview": preview,
                    "local_idx": len(vectors) - 1,
                    "partition_file": str(
                        (permanent_dir / "partition_0.index").resolve()
                    ),
                }

                pbar.update(1)

            if offset is None:
                break

    print(f"Fetched {len(vectors):,} vectors")

    print("\n[3/4] Creating FAISS HNSW index...")
    vectors_array = np.array(vectors, dtype="float32")
    embedding_dim = vectors_array.shape[1]
    index = faiss.IndexHNSWFlat(embedding_dim, 16)
    index.hnsw.efConstruction = 200
    index.add(vectors_array)
    print(f"Created index with {index.ntotal:,} vectors")

    print(f"\n[4/4] Saving to {permanent_dir}...")
    index_file = permanent_dir / "partition_0.index"
    faiss.write_index(index, str(index_file))
    print(f"Index: {index_file}")

    metadata_file = permanent_dir / "metadata.json"
    with open(metadata_file, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"Metadata: {metadata_file}")

    size_mb = (len(vectors) * embedding_dim * 4 * 2) / (1024**2)
    print(f"\nTier 1 size: ~{size_mb:.0f} MB")

    print("\n" + "=" * 70)
    print("TIER 1 SEEDED")
    print("=" * 70)


if __name__ == "__main__":
    main()
