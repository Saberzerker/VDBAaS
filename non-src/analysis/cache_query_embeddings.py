#!/usr/bin/env python3
"""Cache query embeddings for corpus shape profiling.

Extracts queries from manifest JSONL, encodes with e5-base-v2,
saves as .npy for the profiler to load without re-encoding.
"""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = PROJECT_ROOT / "benchmark" / "workloads" / "beir"
OUTPUT_DIR = PROJECT_ROOT / "benchmark" / "results" / "shape_profiles"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def encode_queries(corpus_name: str) -> np.ndarray:
    """Load manifest queries and encode with e5-base-v2."""
    sys.path.insert(0, str(PROJECT_ROOT))
    from benchmark.data_loader import DataLoader

    manifest_path = MANIFEST_DIR / corpus_name / "queries_manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    # Read query texts
    query_texts = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            payload = record.get("payload") or record.get("text", "")
            if payload:
                query_texts.append(str(payload))

    print(f"  {len(query_texts)} queries from {manifest_path.name}")

    # Encode
    loader = DataLoader()
    embeddings = loader.generate_embeddings(query_texts, prefix="query: ")
    print(f"  Encoded: shape={embeddings.shape}")

    # Save
    out_path = OUTPUT_DIR / f"{corpus_name}_queries.npy"
    np.save(str(out_path), embeddings)
    print(f"  Saved to {out_path}")

    return embeddings


if __name__ == "__main__":
    for corpus in ["nfcorpus", "trec-covid"]:
        print(f"\nEncoding {corpus} queries...")
        encode_queries(corpus)
    print("\nDone.")
