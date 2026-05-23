"""
Download and prepare RECOR benchmark for our hybrid VDB system.

Steps:
1. Download RECOR data from HuggingFace
2. Parse benchmark + corpus into our workload format
3. Embed documents with intfloat/e5-base-v2
4. Seed Qdrant collection
5. Create session manifest

Usage:
    python scripts/setup_recor.py --download-only    # Just download data
    python scripts/setup_recor.py --embed-only        # Embed + seed Qdrant
    python scripts/setup_recor.py                     # Full pipeline
"""

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
WORKLOAD_DIR = PROJECT_ROOT / "benchmark" / "workloads" / "recor"
DATA_DIR = PROJECT_ROOT / "data" / "workloads" / "recor"


def download_recor():
    """Download RECOR data from HuggingFace."""
    try:
        from datasets import load_dataset
    except ImportError:
        print("[ERROR] Install datasets: pip install datasets")
        sys.exit(1)

    print("[1/5] Downloading RECOR benchmark data from HuggingFace...")
    ds = load_dataset("RECOR-Benchmark/RECOR", split="train")

    # Save raw data
    raw_dir = WORKLOAD_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # The dataset has benchmark (conversations) and corpus (documents)
    # We need to extract both
    conversations = []
    documents = {}

    for row in ds:
        # Each row is a turn in a conversation
        conversations.append(row)

    print(f"  Downloaded {len(conversations)} turns")

    # Save raw conversations
    with open(raw_dir / "conversations.jsonl", "w") as f:
        for conv in conversations:
            f.write(json.dumps(conv) + "\n")

    print(f"  Saved to {raw_dir / 'conversations.jsonl'}")
    return conversations


def parse_recor(conversations):
    """Parse RECOR conversations into our session manifest format.

    RECOR format (per turn):
        - conversation_id: unique conversation ID
        - turn_number: turn within conversation
        - query: user query text
        - reasoning: retrieval reasoning (optional)
        - relevant_doc_ids: list of relevant document IDs
        - domain: domain name

    We need to create:
        - session_manifest.jsonl: query_id, payload (text), modality, expected_ids, metadata (session_id, turn)
        - corpus.jsonl: doc_id, text for Qdrant seeding
    """
    print("[2/5] Parsing RECOR into workload format...")

    # Group by conversation_id
    convos = {}
    for turn in conversations:
        conv_id = turn.get("conversation_id", turn.get("conv_id", ""))
        if conv_id not in convos:
            convos[conv_id] = []
        convos[conv_id].append(turn)

    # Sort turns within each conversation
    for conv_id in convos:
        convos[conv_id].sort(key=lambda x: x.get("turn_number", x.get("turn", 0)))

    print(f"  Parsed {len(convos)} conversations, {sum(len(v) for v in convos.values())} turns")

    # Create session manifest
    manifest_path = WORKLOAD_DIR / "session_manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    all_doc_ids = set()
    with open(manifest_path, "w") as f:
        for conv_id, turns in convos.items():
            for turn in turns:
                query_text = turn.get("query", turn.get("question", ""))
                expected = turn.get("relevant_doc_ids", turn.get("relevant_docs", []))
                if isinstance(expected, str):
                    expected = [expected]
                expected = [str(e) for e in expected]
                all_doc_ids.update(expected)

                query_id = f"{conv_id}_{turn.get('turn_number', turn.get('turn', 0))}"

                entry = {
                    "query_id": query_id,
                    "payload": query_text,
                    "modality": "text",
                    "expected_ids": expected,
                    "metadata": {
                        "session_id": str(conv_id),
                        "turn": turn.get("turn_number", turn.get("turn", 0)),
                        "domain": turn.get("domain", "unknown"),
                        "reasoning": turn.get("reasoning", ""),
                    },
                }
                f.write(json.dumps(entry) + "\n")

    print(f"  Session manifest: {manifest_path}")
    print(f"  Total unique relevant docs: {len(all_doc_ids)}")

    return convos, all_doc_ids


def download_corpus(all_doc_ids):
    """Download RECOR corpus documents.

    RECOR provides domain-specific document files on HuggingFace.
    We download them and create a unified corpus.
    """
    print("[3/5] Downloading RECOR corpus documents...")

    try:
        from datasets import load_dataset
    except ImportError:
        print("[ERROR] Install datasets: pip install datasets")
        sys.exit(1)

    # RECOR has separate document files per domain
    domains = [
        "biology", "earth_science", "economics", "psychology",
        "robotics", "sustainable_living",
        "Drones", "hardware", "law", "medicalsciences", "politics"
    ]

    corpus_path = WORKLOAD_DIR / "corpus.jsonl"
    doc_count = 0

    with open(corpus_path, "w") as f:
        for domain in domains:
            try:
                ds = load_dataset(
                    "RECOR-Benchmark/RECOR",
                    data_files=f"corpus/{domain}_documents.jsonl",
                    split="train",
                )
                for row in ds:
                    doc_id = str(row.get("doc_id", row.get("id", f"{domain}_{doc_count}")))
                    text = row.get("text", row.get("content", row.get("passage", "")))
                    if text:
                        entry = {
                            "doc_id": doc_id,
                            "text": text,
                            "domain": domain,
                        }
                        f.write(json.dumps(entry) + "\n")
                        doc_count += 1
            except Exception as e:
                print(f"  Warning: Could not load domain {domain}: {e}")
                continue

    print(f"  Corpus: {doc_count} documents saved to {corpus_path}")
    return corpus_path


def embed_and_seed(corpus_path):
    """Embed documents and seed Qdrant collection."""
    print("[4/5] Embedding documents with intfloat/e5-base-v2...")

    import numpy as np
    from sentence_transformers import SentenceTransformer

    # Load corpus
    docs = []
    with open(corpus_path) as f:
        for line in f:
            docs.append(json.loads(line))

    print(f"  Embedding {len(docs)} documents...")

    # Embed with e5-base-v2 (same model as QReCC/CAsT)
    model = SentenceTransformer("intfloat/e5-base-v2")
    texts = [f"passage: {d['text']}" for d in docs]
    embeddings = model.encode(texts, batch_size=256, show_progress_bar=True,
                              normalize_embeddings=True)

    # Save embeddings
    emb_path = DATA_DIR / "embeddings_intfloat_e5-base-v2.npy"
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, embeddings)

    # Save doc IDs
    ids_path = DATA_DIR / "doc_ids.json"
    with open(ids_path, "w") as f:
        json.dump([d["doc_id"] for d in docs], f)

    print(f"  Embeddings saved: {emb_path} ({embeddings.shape})")
    print(f"  Doc IDs saved: {ids_path}")

    # Seed Qdrant
    print("[5/5] Seeding Qdrant collection...")
    seed_qdrant(docs, embeddings)


def seed_qdrant(docs, embeddings):
    """Seed Qdrant cloud collection with RECOR documents."""
    import os
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct, VectorParams, Distance

    url = os.environ.get("QDRANT_URL", "")
    api_key = os.environ.get("QDRANT_API_KEY", "")

    # Load from .env if not in environment
    if not url:
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("QDRANT_URL="):
                    url = line.split("=", 1)[1].strip()
                elif line.startswith("QDRANT_API_KEY="):
                    api_key = line.split("=", 1)[1].strip()

    collection_name = "hybrid_vdb_recor"

    client = QdrantClient(url=url, api_key=api_key, check_compatibility=False)

    # Delete existing collection if present
    try:
        client.delete_collection(collection_name)
        print(f"  Deleted existing collection: {collection_name}")
    except Exception:
        pass

    # Create collection
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=768,
            distance=Distance.COSINE,
        ),
    )
    print(f"  Created collection: {collection_name}")

    # Upload in batches
    batch_size = 100
    for i in range(0, len(docs), batch_size):
        batch_docs = docs[i:i + batch_size]
        batch_embs = embeddings[i:i + batch_size]

        points = []
        for j, (doc, emb) in enumerate(zip(batch_docs, batch_embs)):
            point_id = i + j
            points.append(PointStruct(
                id=point_id,
                vector=emb.tolist(),
                payload={
                    "doc_id": doc["doc_id"],
                    "text": doc["text"][:500],  # Truncate for payload
                    "domain": doc.get("domain", "unknown"),
                    "external_doc_id": f"RECOR_{doc['doc_id']}",
                },
            ))

        client.upsert(collection_name=collection_name, points=points)

        if (i + batch_size) % 1000 == 0:
            print(f"  Uploaded {i + batch_size}/{len(docs)} points...")

    print(f"  Seeded {len(docs)} points into {collection_name}")

    # Save metadata
    metadata = {
        "collection_name": collection_name,
        "num_documents": len(docs),
        "embedding_model": "intfloat/e5-base-v2",
        "embedding_dim": 768,
        "domains": list(set(d.get("domain", "unknown") for d in docs)),
    }
    with open(DATA_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"  Metadata saved: {DATA_DIR / 'metadata.json'}")


def main():
    parser = argparse.ArgumentParser(description="Setup RECOR benchmark")
    parser.add_argument("--download-only", action="store_true",
                        help="Only download data, don't embed/seed")
    parser.add_argument("--embed-only", action="store_true",
                        help="Only embed and seed (assumes data already downloaded)")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip download step (use existing data)")
    args = parser.parse_args()

    if args.embed_only:
        # Load existing corpus
        corpus_path = WORKLOAD_DIR / "corpus.jsonl"
        if not corpus_path.exists():
            print(f"[ERROR] Corpus not found at {corpus_path}. Run without --embed-only first.")
            sys.exit(1)
        embed_and_seed(corpus_path)
        return

    # Download
    if not args.skip_download:
        conversations = download_recor()
    else:
        # Load existing
        raw_path = WORKLOAD_DIR / "raw" / "conversations.jsonl"
        conversations = []
        with open(raw_path) as f:
            for line in f:
                conversations.append(json.loads(line))
        print(f"Loaded {len(conversations)} turns from {raw_path}")

    # Parse
    convos, all_doc_ids = parse_recor(conversations)

    if args.download_only:
        print("\n[DONE] Download complete. Run without --download-only to embed and seed.")
        return

    # Download corpus
    corpus_path = download_corpus(all_doc_ids)

    # Embed and seed
    embed_and_seed(corpus_path)

    print("\n[DONE] RECOR benchmark ready!")
    print(f"  Workload dir: {WORKLOAD_DIR}")
    print(f"  Data dir: {DATA_DIR}")
    print(f"  Qdrant collection: hybrid_vdb_recor")


if __name__ == "__main__":
    main()