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

# Configuration
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "pubmed_qa_full")
DEFAULT_BATCH_SIZE = 100
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384


def _normalize_point_id(raw_id):
    value = str(raw_id)
    if value.isdigit():
        return int(value)
    raise ValueError(
        f"Point id {raw_id!r} is not numeric. This minimal path supports numeric corpus ids only."
    )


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
                    "point_id": _normalize_point_id(doc_id),
                    "text": str(text),
                    "payload": {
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


def _ensure_collection(client: QdrantClient, recreate: bool):
    try:
        client.get_collection(QDRANT_COLLECTION)
        print("[QDRANT] Collection exists")
        if recreate:
            client.delete_collection(QDRANT_COLLECTION)
            print("[QDRANT] Deleted existing collection")
            client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )
            print("[QDRANT] Recreated collection")
    except Exception:
        print("[QDRANT] Creating collection...")
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        print("[QDRANT] Created collection")


def main():
    parser = argparse.ArgumentParser(description="Seed Qdrant Cloud for hybrid benchmarking.")
    parser.add_argument("--corpus-jsonl", type=str, help="Optional JSONL corpus file with doc_id and text fields.")
    parser.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompts.")
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate the collection before upload.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    print("=" * 70)
    print("SEEDING QDRANT CLOUD")
    print("=" * 70)
    print(f"Target: {QDRANT_URL}")
    print(f"Collection: {QDRANT_COLLECTION}")
    print(f"Batch size: {args.batch_size}")
    print(f"Source: {args.corpus_jsonl or 'pubmed_qa/pqa_labeled'}")
    print("=" * 70)

    if not args.yes:
        response = input("\nContinue? (y/n): ")
        if response.lower() != "y":
            print("Aborted.")
            return

    print("\n[1/6] Connecting to Qdrant Cloud...")
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)
    print("[QDRANT] Connected")

    print(f"\n[2/6] Checking collection '{QDRANT_COLLECTION}'...")
    _ensure_collection(client, recreate=args.recreate)

    print("\n[3/6] Loading corpus...")
    records = _load_records(args.corpus_jsonl)
    total_docs = len(records)
    print(f"[DATA] Loaded {total_docs:,} documents")

    print("\n[4/6] Loading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    print(f"[MODEL] Loaded {EMBEDDING_MODEL}")

    print(f"\n[5/6] Processing and uploading {total_docs:,} documents...")
    points = []
    uploaded = 0

    for start_idx in tqdm(range(0, total_docs, args.batch_size), desc="Uploading"):
        batch = records[start_idx : start_idx + args.batch_size]
        embeddings = embedder.encode(
            [record["text"] for record in batch],
            batch_size=min(32, args.batch_size),
            convert_to_numpy=True,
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

        client.upsert(collection_name=QDRANT_COLLECTION, points=points)
        uploaded += len(points)
        points = []

    if points:
        client.upsert(collection_name=QDRANT_COLLECTION, points=points)
        uploaded += len(points)

    print(f"[QDRANT] Uploaded {uploaded:,} vectors")

    print("\n[6/6] Verifying...")
    info = client.get_collection(QDRANT_COLLECTION)
    points_count = getattr(info, "vectors_count", None) or getattr(info, "points_count", 0)
    print(f"[QDRANT] Collection has {points_count:,} vectors")

    storage_mb = points_count * EMBEDDING_DIM * 4 / (1024**2)
    print(f"[QDRANT] Storage: ~{storage_mb:.0f} MB")

    print("\n" + "=" * 70)
    print("SEEDING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
