# scripts/seed_cloud.py

"""
Seed Qdrant Cloud with either the default PubMedQA corpus or a JSONL corpus.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# Setup paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from benchmark.workload_utils import derive_collection_name, resolve_workload_dir
from src.qdrant_ids import to_qdrant_point_id

# Configuration
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
DEFAULT_QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "pubmed_qa_full")
DEFAULT_BATCH_SIZE = 100
EMBEDDING_MODEL = "intfloat/e5-base-v2"
EMBEDDING_DIM = 768


def _load_pubmedqa_records():
    dataset = load_dataset("pubmed_qa", "pqa_labeled", split="train")
    records = []
    for index, item in enumerate(dataset):
        question = item.get("question", "")
        context = " ".join(item.get("context", {}).get("contexts", []))
        full_text = f"{question} {context}".strip()
        records.append(
            {
                "point_id": index,
                "text": full_text,
                "payload": {
                    "doc_id": str(index),
                    "question": question,
                    "context_snippet": context[:200],
                    "source": "pubmed_qa",
                    "index": index,
                },
            }
        )
    return records


def _load_jsonl_records(path: Path):
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            doc_id = record.get("doc_id") or record.get("_id")
            text = record.get("text")
            if doc_id is None or text is None:
                raise ValueError(
                    f"Corpus record on line {line_number} must contain doc_id/_id and text."
                )
            title = str(record.get("title", ""))
            records.append(
                {
                    "point_id": to_qdrant_point_id(doc_id),
                    "text": str(text),
                    "payload": {
                        "doc_id": str(doc_id),
                        "title": title,
                        "text_preview": str(text)[:200],
                        "source": str(record.get("source", "jsonl_corpus")),
                    },
                }
            )
    return records


def _load_records(corpus_jsonl: str | None):
    if corpus_jsonl:
        return _load_jsonl_records(Path(corpus_jsonl).expanduser().resolve())
    return _load_pubmedqa_records()


def _ensure_collection(client: QdrantClient, collection_name: str, recreate: bool):
    try:
        client.get_collection(collection_name)
        print("[QDRANT] Collection exists")
        if recreate:
            client.delete_collection(collection_name)
            print("[QDRANT] Deleted existing collection")
            client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=EMBEDDING_DIM, distance=Distance.COSINE
                ),
            )
            print("[QDRANT] Recreated collection")
    except Exception:
        print("[QDRANT] Creating collection...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        print("[QDRANT] Created collection")


def main():
    parser = argparse.ArgumentParser(
        description="Seed Qdrant Cloud for hybrid benchmarking."
    )
    parser.add_argument(
        "--corpus-jsonl",
        type=str,
        help="Optional JSONL corpus file with doc_id and text fields.",
    )
    parser.add_argument(
        "--workload-dir",
        type=str,
        help="Optional workload directory containing corpus.jsonl.",
    )
    parser.add_argument(
        "--collection-name", type=str, help="Optional Qdrant collection override."
    )
    parser.add_argument(
        "--yes", action="store_true", help="Skip interactive confirmation prompts."
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the collection before upload.",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip batches whose point IDs already exist in the collection (resume mode).",
    )
    args = parser.parse_args()

    resolved_workload_dir = resolve_workload_dir(
        corpus_jsonl=args.corpus_jsonl,
        workload_dir=args.workload_dir,
    )

    corpus_jsonl = args.corpus_jsonl
    if not corpus_jsonl and resolved_workload_dir:
        candidate = resolved_workload_dir / "corpus.jsonl"
        if not candidate.exists():
            raise FileNotFoundError(f"Workload corpus not found: {candidate}")
        corpus_jsonl = str(candidate)

    if args.collection_name:
        collection_name = args.collection_name
    elif resolved_workload_dir:
        collection_name = derive_collection_name(resolved_workload_dir)
    else:
        collection_name = DEFAULT_QDRANT_COLLECTION

    print("=" * 70)
    print("SEEDING QDRANT CLOUD")
    print("=" * 70)
    print(f"Target: {QDRANT_URL}")
    print(f"Collection: {collection_name}")
    print(f"Batch size: {args.batch_size}")
    print(f"Source: {corpus_jsonl or 'pubmed_qa/pqa_labeled'}")
    print("=" * 70)

    if not args.yes:
        response = input("\nContinue? (y/n): ")
        if response.lower() != "y":
            print("Aborted.")
            return

    print("\n[1/6] Connecting to Qdrant Cloud...")
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)
    print("[QDRANT] Connected")

    print(f"\n[2/6] Checking collection '{collection_name}'...")
    _ensure_collection(client, collection_name=collection_name, recreate=args.recreate)

    print("\n[3/6] Loading corpus...")
    records = _load_records(corpus_jsonl)
    total_docs = len(records)
    print(f"[DATA] Loaded {total_docs:,} documents")

    print("\n[4/6] Loading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    print(f"[MODEL] Loaded {EMBEDDING_MODEL}")

    existing_ids = set()
    if args.skip_existing:
        print("[RESUME] Scanning existing points in collection...")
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
        print(f"[RESUME] Found {len(existing_ids):,} existing points -- will skip them")

    print(f"\n[5/6] Processing and uploading {total_docs:,} documents...")
    points = []
    uploaded = 0
    skipped = 0

    for start_idx in tqdm(range(0, total_docs, args.batch_size), desc="Uploading"):
        batch = records[start_idx : start_idx + args.batch_size]
        if args.skip_existing and all(r["point_id"] in existing_ids for r in batch):
            skipped += len(batch)
            continue
        embeddings = embedder.encode(
            [f"passage: {record['text']}" for record in batch],
            batch_size=min(32, args.batch_size),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for record, embedding in zip(batch, embeddings):
            points.append(
                PointStruct(
                    id=record["point_id"],
                    vector=embedding.tolist(),
                    payload=record["payload"],
                )
            )

        client.upsert(collection_name=collection_name, points=points)
        uploaded += len(points)
        points = []

    if points:
        client.upsert(collection_name=collection_name, points=points)
        uploaded += len(points)

    print(f"[QDRANT] Uploaded {uploaded:,} vectors ({skipped:,} skipped as existing)")

    print("\n[6/6] Verifying...")
    info = client.get_collection(collection_name)
    points_count = getattr(info, "vectors_count", None) or getattr(
        info, "points_count", 0
    )
    print(f"[QDRANT] Collection has {points_count:,} vectors")

    storage_mb = points_count * EMBEDDING_DIM * 4 / (1024**2)
    print(f"[QDRANT] Storage: ~{storage_mb:.0f} MB")

    print("\n" + "=" * 70)
    print("SEEDING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
