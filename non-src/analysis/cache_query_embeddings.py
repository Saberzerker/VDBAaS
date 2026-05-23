#!/usr/bin/env python3
"""Cache query embeddings for corpus shape profiling.

Extracts queries from manifest JSONL, encodes with e5-base-v2,
saves as .npy for the profiler to load without re-encoding.

Usage:
    python non-src/analysis/cache_query_embeddings.py              # all datasets
    python non-src/analysis/cache_query_embeddings.py nfcorpus     # single dataset
    python non-src/analysis/cache_query_embeddings.py nfcorpus scifact qrecc
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
WORKLOADS_DIR = PROJECT_ROOT / "benchmark" / "workloads"
OUTPUT_DIR = PROJECT_ROOT / "benchmark" / "results" / "shape_profiles"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Dataset configuration: (workloads_path, manifest_filename, output_filename)
DATASETS = {
    "nfcorpus": (WORKLOADS_DIR / "beir" / "nfcorpus", "queries_manifest.jsonl", "nfcorpus_queries.npy"),
    "scifact": (WORKLOADS_DIR / "beir" / "scifact", "queries_manifest.jsonl", "scifact_queries.npy"),
    "trec-covid": (WORKLOADS_DIR / "beir" / "trec-covid", "queries_manifest.jsonl", "trec-covid_queries.npy"),
    "qrecc": (WORKLOADS_DIR / "qrecc", "session_manifest_quick.jsonl", "qrecc_quick_queries.npy"),
    "cast2020": (WORKLOADS_DIR / "cast2020", "session_manifest.jsonl", "cast2020_queries.npy"),
}


def extract_unique_queries(manifest_path: Path) -> list:
    """Extract unique queries from manifest JSONL (handles both query and session formats)."""
    query_texts = []
    seen_queries = set()

    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)

            # Handle query manifest format: direct query text
            if "payload" in record or "text" in record:
                payload = record.get("payload") or record.get("text", "")
                if payload and payload not in seen_queries:
                    query_texts.append(str(payload))
                    seen_queries.add(payload)

            # Handle session manifest format: queries in turns
            elif "turns" in record:
                for turn in record.get("turns", []):
                    query = turn.get("query", "")
                    if query and query not in seen_queries:
                        query_texts.append(str(query))
                        seen_queries.add(query)

    return query_texts


def encode_queries(corpus_name: str) -> np.ndarray:
    """Load manifest queries and encode with e5-base-v2."""
    if corpus_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {corpus_name}. Known: {list(DATASETS.keys())}")

    sys.path.insert(0, str(PROJECT_ROOT))
    from benchmark.data_loader import DataLoader

    workload_path, manifest_file, output_file = DATASETS[corpus_name]
    manifest_path = workload_path / manifest_file

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    # Read query texts
    query_texts = extract_unique_queries(manifest_path)
    print(f"  {len(query_texts)} unique queries from {manifest_file}")

    # Encode
    loader = DataLoader()
    embeddings = loader.generate_embeddings(query_texts, prefix="query: ")
    print(f"  Encoded: shape={embeddings.shape}")

    # Save
    out_path = OUTPUT_DIR / output_file
    np.save(str(out_path), embeddings)
    print(f"  Saved to {out_path}")

    return embeddings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cache query embeddings for benchmarks")
    parser.add_argument("datasets", nargs="*", help="Datasets to cache (default: all)")
    args = parser.parse_args()

    datasets = args.datasets or ["nfcorpus", "scifact", "trec-covid", "qrecc", "cast2020"]

    for corpus in datasets:
        print(f"\nEncoding {corpus} queries...")
        try:
            encode_queries(corpus)
        except (FileNotFoundError, ValueError) as e:
            print(f"  [!] {corpus}: {e}")
    print("\nDone.")
