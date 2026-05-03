"""
Prepare QReCC workload directory for seeding and benchmarking.

Converts documents.jsonl (id, text, metadata) to corpus.jsonl (doc_id, text, title, source)
format expected by seed_cloud.py and the benchmark runner.

Also creates metadata.json with corpus stats.
"""

import json
import os
from pathlib import Path

DATA_DIR = Path(r"C:\Users\makar\new_vdb_testing\benchmark\workloads\qrecc")


def prepare_corpus():
    """Convert documents.jsonl to corpus.jsonl format."""
    docs_path = DATA_DIR / "documents.jsonl"
    corpus_path = DATA_DIR / "corpus.jsonl"

    docs = []
    with open(docs_path, 'r', encoding='utf-8') as f:
        for line in f:
            docs.append(json.loads(line))

    print(f"Loaded {len(docs)} documents from {docs_path}")

    # Convert to corpus.jsonl format (doc_id, text, title, source)
    with open(corpus_path, 'w', encoding='utf-8') as f:
        for doc in docs:
            corpus_entry = {
                "doc_id": doc["id"],
                "text": doc["text"],
                "title": doc["metadata"].get("passage_url", "").split("/")[-1][:100],
                "source": "qrecc",
            }
            f.write(json.dumps(corpus_entry) + '\n')

    print(f"Wrote {len(docs)} entries to {corpus_path}")

    # Create metadata.json
    metadata = {
        "dataset": "qrecc",
        "corpus_count": len(docs),
        "description": "QReCC conversational QA - ground truth passages as documents",
        "embedding_model": "intfloat/e5-base-v2",
        "note": "Documents are Truth_answer text from QReCC training set, used as passage proxies"
    }
    metadata_path = DATA_DIR / "metadata.json"
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print(f"Wrote metadata to {metadata_path}")

    # Verify manifest compatibility
    manifest_path = DATA_DIR / "session_manifest.jsonl"
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest_entries = [json.loads(l) for l in f]

    # Check that expected_ids reference valid doc_ids
    doc_ids = {doc["id"] for doc in docs}
    missing = 0
    total_expected = 0
    for entry in manifest_entries:
        for eid in entry.get("expected_ids", []):
            total_expected += 1
            if eid not in doc_ids:
                missing += 1

    print(f"\nManifest verification:")
    print(f"  Total expected_ids references: {total_expected}")
    print(f"  Missing from corpus: {missing}")
    print(f"  Coverage: {(1 - missing/total_expected)*100:.1f}%" if total_expected > 0 else "  No expected_ids")


if __name__ == "__main__":
    prepare_corpus()