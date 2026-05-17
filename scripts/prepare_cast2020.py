#!/usr/bin/env python3
"""
Prepare TREC CAsT 2020 data for benchmarking.

Strategy: Extract a subset of MS MARCO passages that includes:
1. All relevant passages from qrels
2. Total ~5-6K passages (just the relevant ones — enough for cloud ceiling)

Then encode with e5-base-v2 and save for Qdrant loading.

NOTE: ir_datasets doc_store fails on 38M MS MARCO passages (encoding error).
      Instead, we read collection.tsv directly and extract only relevant doc IDs.
"""

import json
import os
import sys
from pathlib import Path
from collections import defaultdict

import ir_datasets
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "benchmark" / "workloads" / "cast2020"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# MS MARCO passage collection — already downloaded by ir_datasets
MSMARCO_COLLECTION = Path.home() / ".ir_datasets" / "msmarco-passage" / "collection.tsv"


def load_msmarco_passages(target_ids: set[str]) -> dict[str, str]:
    """Read MS MARCO collection.tsv and extract only target doc IDs.
    
    collection.tsv format: <doc_id>\\t<text>\\n
    ~8.8M rows, ~3GB file. We stream through it once.
    """
    if not MSMARCO_COLLECTION.exists():
        raise FileNotFoundError(
            f"MS MARCO collection not found at {MSMARCO_COLLECTION}. "
            "Run: ir_datasets.load('msmarco-passage') to download."
        )
    
    doc_texts = {}
    found = 0
    total = len(target_ids)
    
    print(f"  Scanning {MSMARCO_COLLECTION.name} for {total} target doc IDs...")
    with open(MSMARCO_COLLECTION, "r", encoding="utf-8", errors="replace") as f:
        for line in tqdm(f, desc="Scanning MS MARCO", total=8_841_823):
            parts = line.split("\t", 1)
            if len(parts) < 2:
                continue
            doc_id = parts[0]
            # CAsT doc IDs are like "MARCO_12345" — strip prefix for lookup
            numeric_id = doc_id
            if numeric_id in target_ids or f"MARCO_{numeric_id}" in target_ids:
                text = parts[1].strip()
                # Store under both forms for flexibility
                doc_texts[doc_id] = text
                doc_texts[f"MARCO_{doc_id}"] = text
                found += 1
                if found >= total:
                    break
    
    return doc_texts


def main():
    print("Loading CAsT 2020 queries and qrels...")
    ds = ir_datasets.load('trec-cast/v1/2020')
    
    # Extract queries and qrels (fast, no doc store needed)
    queries = list(ds.queries_iter())
    qrels = list(ds.qrels_iter())
    
    print(f"  Queries: {len(queries)}")
    print(f"  Qrels: {len(qrels)}")
    
    # Get relevant doc IDs
    relevant_docs = set()
    for qrel in qrels:
        if qrel.relevance > 0:
            relevant_docs.add(qrel.doc_id)
    print(f"  Unique relevant docs: {len(relevant_docs)}")
    
    # Show sample doc IDs to understand format
    sample_ids = list(relevant_docs)[:5]
    print(f"  Sample doc IDs: {sample_ids}")
    
    # Build query manifest grouped by topic
    topics = defaultdict(list)
    for q in queries:
        topics[q.topic_number].append({
            'query_id': q.query_id,
            'turn_number': q.turn_number,
            'raw_utterance': q.raw_utterance,
            'manual_rewritten': q.manual_rewritten_utterance,
            'automatic_rewritten': q.automatic_rewritten_utterance,
        })
    
    # Build qrels dict: query_id -> list of relevant doc_ids
    qrels_dict = defaultdict(list)
    for qrel in qrels:
        if qrel.relevance > 0:
            qrels_dict[qrel.query_id].append(qrel.doc_id)
    
    print(f"  Topics: {len(topics)}")
    print(f"  Queries with qrels: {len(qrels_dict)}")
    
    # Fetch passage texts from MS MARCO collection.tsv directly
    # (bypasses ir_datasets doc_store which fails on 38M docs)
    print("\nFetching relevant passage texts from MS MARCO collection.tsv...")
    
    # CAsT doc IDs may be "MARCO_12345" format — build lookup set with both forms
    lookup_ids = set()
    for doc_id in relevant_docs:
        lookup_ids.add(doc_id)
        # If doc_id is "MARCO_12345", also add "12345"
        if doc_id.startswith("MARCO_"):
            lookup_ids.add(doc_id[6:])  # strip "MARCO_" prefix
        else:
            lookup_ids.add(f"MARCO_{doc_id}")  # add "MARCO_" prefix
    
    doc_texts = load_msmarco_passages(lookup_ids)
    
    # Map back to original doc IDs
    resolved_texts = {}
    for doc_id in relevant_docs:
        if doc_id in doc_texts:
            resolved_texts[doc_id] = doc_texts[doc_id]
        elif doc_id.startswith("MARCO_"):
            numeric = doc_id[6:]
            if numeric in doc_texts:
                resolved_texts[doc_id] = doc_texts[numeric]
        else:
            if f"MARCO_{doc_id}" in doc_texts:
                resolved_texts[doc_id] = doc_texts[f"MARCO_{doc_id}"]
    
    print(f"  Resolved {len(resolved_texts)} / {len(relevant_docs)} passage texts")
    
    if len(resolved_texts) < len(relevant_docs) * 0.9:
        missing = relevant_docs - set(resolved_texts.keys())
        print(f"  WARNING: {len(missing)} doc IDs not found in MS MARCO collection!")
        print(f"  Sample missing: {list(missing)[:5]}")
    
    # Build corpus.jsonl
    corpus = []
    for doc_id, text in resolved_texts.items():
        corpus.append({
            '_id': doc_id,
            'text': text,
            'title': '',
        })
    
    # Build session manifest
    manifest = []
    for topic_num, topic_queries in sorted(topics.items()):
        for q in topic_queries:
            qid = q['query_id']
            expected = qrels_dict.get(qid, [])
            manifest.append({
                'query_id': qid,
                'payload': q['manual_rewritten'] or q['automatic_rewritten'] or q['raw_utterance'],
                'expected_ids': expected,
                'session_id': str(topic_num),
                'turn_id': q['turn_number'],
                'has_ground_truth': len(expected) > 0,
            })
    
    # Save corpus
    corpus_path = OUTPUT_DIR / 'corpus.jsonl'
    with open(corpus_path, 'w') as f:
        for doc in corpus:
            f.write(json.dumps(doc) + '\n')
    print(f"\nSaved corpus: {corpus_path} ({len(corpus)} docs)")
    
    # Save manifest
    manifest_path = OUTPUT_DIR / 'session_manifest.jsonl'
    with open(manifest_path, 'w') as f:
        for entry in manifest:
            f.write(json.dumps(entry) + '\n')
    print(f"Saved manifest: {manifest_path} ({len(manifest)} queries)")
    
    # Save metadata
    metadata = {
        'name': 'trec-cast-2020',
        'description': 'TREC CAsT 2020 — Conversational passage retrieval',
        'corpus_count': len(corpus),
        'query_count': len(manifest),
        'labeled_query_count': sum(1 for m in manifest if m['has_ground_truth']),
        'session_count': len(topics),
        'avg_turns_per_session': len(manifest) / len(topics),
        'embedding_model': 'intfloat/e5-base-v2',
        'embedding_dim': 768,
    }
    metadata_path = OUTPUT_DIR / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata: {metadata_path}")
    
    # Encode with e5-base-v2
    print("\nEncoding passages with e5-base-v2...")
    model = SentenceTransformer('intfloat/e5-base-v2')
    texts = [f"passage: {doc['text']}" for doc in corpus]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=256)
    embeddings_path = OUTPUT_DIR / 'embeddings_intfloat_e5-base-v2.npy'
    np.save(embeddings_path, embeddings)
    print(f"Saved embeddings: {embeddings_path} (shape={embeddings.shape})")
    
    print("\nCAsT 2020 data prep complete!")
    print(f"  Corpus: {len(corpus)} passages")
    print(f"  Queries: {len(manifest)} ({sum(1 for m in manifest if m['has_ground_truth'])} labeled)")
    print(f"  Sessions: {len(topics)}")
    print(f"  Embeddings: {embeddings.shape}")

if __name__ == '__main__':
    main()