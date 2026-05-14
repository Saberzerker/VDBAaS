#!/usr/bin/env python3
"""
TREC CAsT 2020 Data Preparation for Release-04.

Downloads and prepares TREC Conversational Assistance Track 2020 data
for our benchmark framework. Creates:
  - benchmark/workloads/trec_cast/cast2020/corpus.jsonl
  - benchmark/workloads/trec_cast/cast2020/session_manifest.jsonl
  - benchmark/workloads/trec_cast/cast2020/metadata.json

Then encodes corpus with e5-base-v2 and uploads to Qdrant cluster 2.

Usage:
    python -X utf8 scripts/prepare_cast2020.py
    python -X utf8 scripts/prepare_cast2020.py --skip-upload

Author: Dr. Arjun Rao
"""

import sys
import os
import json
import time
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "benchmark" / "workloads" / "trec_cast" / "cast2020"
COLLECTION_NAME = "hybrid_vdb_cast2020"
SYSTEM_MODEL = "intfloat/e5-base-v2"


# ──────────────────────────────────────────────────────────
# Step 1: Download CAsT 2020 Data
# ──────────────────────────────────────────────────────────

def download_cast_data():
    """Download TREC CAsT 2020 topics, qrels, and corpus."""
    import requests

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # TREC CAsT 2020 URLs
    # Topics: conversation turns with manual + auto rewrites
    # Qrels: relevance judgments
    # Corpus: TREC DL + MS MARCO passages

    urls = {
        "topics": "https://raw.githubusercontent.com/daltonj/treccast/master/2020/2020_manual_evaluation_topics_v1.0.json",
        "topics_auto": "https://raw.githubusercontent.com/daltonj/treccast/master/2020/2020_automatic_evaluation_topics_v1.0.json",
        "qrels": "https://trec.nist.gov/data/cast2020_qrels.txt",
    }

    raw_dir = OUTPUT_DIR / "raw"
    raw_dir.mkdir(exist_ok=True)

    for name, url in urls.items():
        out_path = raw_dir / f"{name}.json" if name.startswith("topics") else raw_dir / f"{name}.txt"
        if out_path.exists():
            print(f"[DOWNLOAD] {name} already exists, skipping")
            continue

        print(f"[DOWNLOAD] Fetching {name} from {url}...")
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            out_path.write_bytes(resp.content)
            print(f"[DOWNLOAD] Saved to {out_path} ({len(resp.content):,} bytes)")
        except Exception as e:
            print(f"[DOWNLOAD] Failed: {e}")
            print(f"[DOWNLOAD] Will try alternative sources...")

    return raw_dir


# ──────────────────────────────────────────────────────────
# Step 2: Build Corpus from MS MARCO
# ──────────────────────────────────────────────────────────

def build_corpus_from_msmarco(raw_dir: Path):
    """Build corpus.jsonl from MS MARCO passages used in CAsT 2020.

    CAsT 2020 uses TREC DL 2019 + 2020 passages (subset of MS MARCO).
    We'll download the passage collection and index the relevant ones.
    """
    import requests

    corpus_path = OUTPUT_DIR / "corpus.jsonl"
    if corpus_path.exists():
        count = sum(1 for _ in open(corpus_path, "r", encoding="utf-8"))
        print(f"[CORPUS] Already exists with {count:,} passages, skipping")
        return

    # Download MS MARCO passage collection (small, ~500MB)
    msmarco_url = "https://msmarco.blob.core.windows.net/msmarcoranking/collectionandqueries.tar.gz"
    msmarco_dir = raw_dir / "msmarco"
    msmarco_dir.mkdir(exist_ok=True)
    tsv_path = msmarco_dir / "collection.tsv"

    if not tsv_path.exists():
        archive_path = msmarco_dir / "collectionandqueries.tar.gz"
        if not archive_path.exists():
            print(f"[CORPUS] Downloading MS MARCO collection...")
            try:
                resp = requests.get(msmarco_url, timeout=300, stream=True)
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with open(archive_path, "wb") as f:
                    for chunk in tqdm(resp.iter_content(chunk_size=8192), total=total // 8192):
                        f.write(chunk)
            except Exception as e:
                print(f"[CORPUS] Download failed: {e}")
                print("[CORPUS] Trying alternative: just using CAsT-relevant passages...")

        # Extract
        if archive_path.exists():
            import tarfile
            print(f"[CORPUS] Extracting...")
            with tarfile.open(archive_path, "r:gz") as tar:
                tar.extractall(path=msmarco_dir)

    # Build corpus.jsonl
    print(f"[CORPUS] Building corpus.jsonl from MS MARCO passages...")

    if tsv_path.exists():
        doc_count = 0
        with open(corpus_path, "w", encoding="utf-8") as out:
            with open(tsv_path, "r", encoding="utf-8") as f:
                for line in tqdm(f, desc="Building corpus"):
                    parts = line.strip().split("\t")
                    if len(parts) >= 2:
                        doc_id = f"msmarco-{parts[0]}"
                        text = parts[1]
                        out.write(json.dumps({
                            "doc_id": doc_id,
                            "text": text,
                            "title": "",
                            "source": "msmarco_passage",
                        }) + "\n")
                        doc_count += 1
        print(f"[CORPUS] Built corpus with {doc_count:,} passages")
    else:
        # Fallback: extract passages from qrels
        print("[CORPUS] No MS MARCO available. Building from qrels only...")
        qrels_path = raw_dir / "qrels.txt"
        if qrels_path.exists():
            relevant_pids = set()
            with open(qrels_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        relevant_pids.add(parts[2])

            print(f"[CORPUS] Found {len(relevant_pids):,} relevant passage IDs in qrels")
            print("[CORPUS] WARNING: corpus will only contain judged passages, not full collection")
            print("[CORPUS] This limits retrieval to judged passages only")


# ──────────────────────────────────────────────────────────
# Step 3: Build Session Manifest
# ──────────────────────────────────────────────────────────

def build_session_manifest(raw_dir: Path):
    """Build session_manifest.jsonl from CAsT 2020 topics + qrels."""
    topics_path = raw_dir / "topics.json"
    qrels_path = raw_dir / "qrels.txt"

    manifest_path = OUTPUT_DIR / "session_manifest.jsonl"
    if manifest_path.exists():
        count = sum(1 for _ in open(manifest_path, "r", encoding="utf-8"))
        print(f"[MANIFEST] Already exists with {count:,} queries, skipping")
        return

    # Load qrels
    qrels = {}  # (topic_id, turn) -> [doc_ids]
    if qrels_path.exists():
        with open(qrels_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 4:
                    topic_turn = f"{parts[0]}_{parts[1]}"
                    doc_id = f"msmarco-{parts[2]}"
                    relevance = int(parts[3])
                    if relevance > 0:  # Only relevant docs
                        qrels.setdefault(topic_turn, []).append(doc_id)

    print(f"[MANIFEST] Loaded qrels for {len(qrels)} topic-turn pairs")

    # Load topics
    if not topics_path.exists():
        print("[MANIFEST] No topics file found")
        return

    with open(topics_path, "r", encoding="utf-8") as f:
        topics = json.load(f)

    # Build manifest
    queries = []
    for topic in topics:
        topic_id = str(topic.get("number", topic.get("topic_id", "")))
        turns = topic.get("turn", topic.get("turns", []))
        context = []

        for turn in turns:
            turn_num = str(turn.get("number", turn.get("turn_id", "")))
            query_id = f"CAST-{topic_id}-{turn_num}"

            # Get query text (manual rewrite preferred)
            raw_query = turn.get("raw_utterance", turn.get("raw_query", ""))
            manual_rewrite = turn.get("manual_rewritten_utterance",
                                       turn.get("manual_rewrite", ""))
            auto_rewrite = turn.get("automatic_rewritten_utterance",
                                     turn.get("auto_rewrite", ""))

            query_text = manual_rewrite or auto_rewrite or raw_query

            # Get expected IDs from qrels
            topic_turn_key = f"{topic_id}_{turn_num}"
            expected = qrels.get(topic_turn_key, [])

            queries.append({
                "query_id": query_id,
                "payload": query_text,
                "modality": "text",
                "expected_ids": expected,
                "query_type": "session",
                "metadata": {
                    "dataset": "TREC-CAsT-2020",
                    "session_id": f"cast_conv_{topic_id}",
                    "turn_id": int(turn_num),
                    "total_turns": len(turns),
                    "order_index": int(turn_num) - 1,
                    "raw_query": raw_query,
                    "manual_rewrite": manual_rewrite,
                    "auto_rewrite": auto_rewrite,
                    "context": list(context),
                    "has_ground_truth": len(expected) > 0,
                }
            })

            # Update context for next turn
            context.append(raw_query)

    # Write manifest
    with open(manifest_path, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q) + "\n")

    gt_count = sum(1 for q in queries if q["expected_ids"])
    print(f"[MANIFEST] Built manifest with {len(queries):,} queries "
          f"({gt_count:,} with ground truth)")


# ──────────────────────────────────────────────────────────
# Step 4: Write Metadata
# ──────────────────────────────────────────────────────────

def write_metadata():
    """Write metadata.json for the workload."""
    corpus_path = OUTPUT_DIR / "corpus.jsonl"
    corpus_count = sum(1 for _ in open(corpus_path, "r", encoding="utf-8")) if corpus_path.exists() else 0

    meta = {
        "dataset": "TREC-CAsT-2020",
        "corpus_count": corpus_count,
        "description": "TREC Conversational Assistance Track 2020 - MS MARCO passages",
        "embedding_model": SYSTEM_MODEL,
        "source": "https://github.com/daltonj/treccast",
    }

    meta_path = OUTPUT_DIR / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[META] Wrote metadata.json: {corpus_count:,} passages")


# ──────────────────────────────────────────────────────────
# Step 5: Encode + Upload to Qdrant Cluster 2
# ──────────────────────────────────────────────────────────

def encode_and_upload(skip_upload: bool = False):
    """Encode corpus with e5-base-v2 and upload to Qdrant cluster 2."""
    from sentence_transformers import SentenceTransformer
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams, PointStruct

    corpus_path = OUTPUT_DIR / "corpus.jsonl"
    if not corpus_path.exists():
        print("[UPLOAD] No corpus.jsonl found, skipping")
        return

    # Load corpus
    docs = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            docs.append(json.loads(line))

    print(f"[UPLOAD] {len(docs):,} documents to encode")

    # Encode in batches
    model = SentenceTransformer(SYSTEM_MODEL)
    texts = [f"passage: {d['text']}" for d in docs]
    embeddings = model.encode(
        texts, batch_size=256, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    )
    print(f"[UPLOAD] Encoded {embeddings.shape[0]:,} vectors, dim={embeddings.shape[1]}")

    # Save embeddings cache
    cache_path = OUTPUT_DIR / f"embeddings_{SYSTEM_MODEL.replace('/', '_')}.npy"
    np.save(str(cache_path), embeddings)

    if skip_upload:
        print("[UPLOAD] --skip-upload flag set, skipping Qdrant upload")
        return

    # Connect to cluster 2
    from dotenv import load_dotenv
    load_dotenv()

    url2 = os.getenv("QDRANT_URL_2", "")
    key2 = os.getenv("QDRANT_API_KEY_2", "")
    if not url2 or not key2:
        print("[UPLOAD] QDRANT_URL_2 or QDRANT_API_KEY_2 not set, skipping upload")
        return

    client = QdrantClient(url=url2, api_key=key2)
    dim = embeddings.shape[1]

    # Create collection
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"[UPLOAD] Deleted existing collection '{COLLECTION_NAME}'")
    except Exception:
        pass

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    print(f"[UPLOAD] Created collection '{COLLECTION_NAME}' (dim={dim})")

    # Upload in batches
    batch_size = 100
    for start in tqdm(range(0, len(docs), batch_size), desc="Uploading"):
        end = min(start + batch_size, len(docs))
        points = []
        for j in range(start, end):
            points.append(PointStruct(
                id=j + 1,  # 1-indexed
                vector=embeddings[j].tolist(),
                payload={
                    "doc_id": docs[j]["doc_id"],
                    "text": docs[j]["text"][:500],  # Truncate for payload size
                    "title": docs[j].get("title", ""),
                    "source": docs[j].get("source", "cast2020"),
                },
            ))
        client.upsert(collection_name=COLLECTION_NAME, points=points)

    # Verify
    info = client.get_collection(COLLECTION_NAME)
    count = getattr(info, "vectors_count", getattr(info, "points_count", 0))
    print(f"[UPLOAD] Done. Collection '{COLLECTION_NAME}': {count:,} points")


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Prepare TREC CAsT 2020 for benchmarking")
    parser.add_argument("--skip-upload", action="store_true",
                       help="Skip Qdrant upload (just prepare data)")
    parser.add_argument("--skip-download", action="store_true",
                       help="Skip download (use existing raw data)")
    args = parser.parse_args()

    print("=" * 70)
    print("TREC CAsT 2020 DATA PREPARATION")
    print("=" * 70)

    # Step 1: Download
    if not args.skip_download:
        raw_dir = download_cast_data()
    else:
        raw_dir = OUTPUT_DIR / "raw"

    # Step 2: Build corpus
    build_corpus_from_msmarco(raw_dir)

    # Step 3: Build manifest
    build_session_manifest(raw_dir)

    # Step 4: Write metadata
    write_metadata()

    # Step 5: Encode + Upload
    encode_and_upload(skip_upload=args.skip_upload)

    print("\n" + "=" * 70)
    print("DONE. To run benchmark:")
    print(f"  python -X utf8 benchmark/benchmark.py "
          f"--manifest-file benchmark/workloads/trec_cast/cast2020/session_manifest.jsonl "
          f"--variant cloud_only --collection-name {COLLECTION_NAME}")
    print("=" * 70)


if __name__ == "__main__":
    main()
