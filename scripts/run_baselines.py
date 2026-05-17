#!/usr/bin/env python3
"""
Comprehensive Baseline Runner for CLEF 2026 Paper Comparisons.

Runs all fair baselines at our scale:
  - BM25 (keyword floor)
  - Random 15% subset (cache policy floor)
  - External retriever models (DPR, MPNet, MiniLM) on same corpus + eval

All baselines use the EXACT same corpus, queries, and eval as our system.
No Qdrant needed — purely local FAISS + BM25.

Usage:
    python -X utf8 scripts/run_baselines.py --method bm25 --workload qrecc
    python -X utf8 scripts/run_baselines.py --method all --workload all
    python -X utf8 scripts/run_baselines.py --method random_15pct --workload beir/nfcorpus
    python -X utf8 scripts/run_baselines.py --method retriever --model facebook/dpr-ctx_encoder-multiset-base --workload qrecc

Author: Dr. Arjun Rao
"""

import sys
import os
import json
import time
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.eval_metrics import compute_ranking_metrics, summarize_query_metrics


# ──────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────

def load_corpus(workload_dir: Path) -> Tuple[List[str], List[str]]:
    """Load corpus doc_ids and texts from corpus.jsonl."""
    corpus_path = workload_dir / "corpus.jsonl"
    if not corpus_path.exists():
        raise FileNotFoundError(f"No corpus.jsonl in {workload_dir}")

    doc_ids, texts = [], []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            doc_ids.append(str(doc["doc_id"]))
            # Combine title + text for BM25 / encoding
            text_parts = []
            if doc.get("title"):
                text_parts.append(doc["title"])
            if doc.get("text"):
                text_parts.append(doc["text"])
            texts.append(" ".join(text_parts))

    print(f"[CORPUS] Loaded {len(doc_ids):,} documents from {corpus_path.name}")
    return doc_ids, texts


def load_queries(manifest_path: Path) -> Tuple[List[str], List[str], List[List[str]], List[dict]]:
    """Load queries from session_manifest.jsonl."""
    query_ids, query_texts, expected_ids_list, metadata_list = [], [], [], []

    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            payload = record.get("payload") or record.get("text", "")
            query_ids.append(str(record.get("query_id", f"q_{len(query_ids)}")))
            query_texts.append(str(payload))
            expected_ids_list.append(
                [str(eid) for eid in record.get("expected_ids", [])]
            )
            metadata_list.append(dict(record.get("metadata", {})))

    print(f"[QUERIES] Loaded {len(query_ids):,} queries from {manifest_path.name}")
    return query_ids, query_texts, expected_ids_list, metadata_list


def load_corpus_embeddings(workload_dir: Path, model_name: str, texts: List[str],
                           prefix: str = "passage: ") -> np.ndarray:
    """Load or generate corpus embeddings with any SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    # Cache embeddings to avoid re-encoding
    safe_model_name = model_name.replace("/", "_")
    cache_path = workload_dir / f"embeddings_{safe_model_name}.npy"
    if cache_path.exists():
        embeddings = np.load(str(cache_path))
        if embeddings.shape[0] == len(texts):
            print(f"[EMBED] Loaded cached embeddings from {cache_path.name} shape={embeddings.shape}")
            return embeddings
        else:
            print(f"[EMBED] Cache size mismatch, re-encoding...")

    print(f"[EMBED] Encoding {len(texts):,} docs with {model_name}...")
    model = SentenceTransformer(model_name)

    # E5-style prefix
    if prefix and ("e5" in model_name.lower() or "intfloat" in model_name.lower()):
        prefixed = [f"{prefix}{t}" for t in texts]
    else:
        prefixed = texts

    embeddings = model.encode(
        prefixed, batch_size=128, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    )
    np.save(str(cache_path), embeddings)
    print(f"[EMBED] Saved embeddings to {cache_path.name} shape={embeddings.shape}")
    return embeddings


def encode_queries(query_texts: List[str], model_name: str,
                   prefix: str = "query: ") -> np.ndarray:
    """Encode queries with a SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    if prefix and ("e5" in model_name.lower() or "intfloat" in model_name.lower()):
        prefixed = [f"{prefix}{t}" for t in query_texts]
    else:
        prefixed = query_texts

    embeddings = model.encode(
        prefixed, batch_size=128, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    )
    return embeddings


# ──────────────────────────────────────────────────────────
# BM25 Baseline
# ──────────────────────────────────────────────────────────

def run_bm25(doc_ids: List[str], doc_texts: List[str],
             query_ids: List[str], query_texts: List[str],
             expected_ids_list: List[List[str]],
             top_k: int = 5) -> List[Dict]:
    """Run BM25Okapi baseline."""
    from rank_bm25 import BM25Okapi

    print("\n[BM25] Tokenizing corpus...")
    tokenized_corpus = [doc.lower().split() for doc in doc_texts]
    bm25 = BM25Okapi(tokenized_corpus)

    results = []
    for i, qtext in enumerate(tqdm(query_texts, desc="BM25 queries")):
        start = time.time()
        tokenized_query = qtext.lower().split()
        scores = bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        latency_ms = (time.time() - start) * 1000

        retrieved_ids = [doc_ids[idx] for idx in top_indices]
        ranking = compute_ranking_metrics(retrieved_ids, expected_ids_list[i], k=top_k)

        row = {
            "query_num": i + 1,
            "query_id": query_ids[i],
            "query_text": qtext[:80],
            "latency_ms": latency_ms,
            "source": "bm25",
            "variant": "bm25",
            "served_locally": True,
        }
        if ranking:
            row.update(ranking)
        results.append(row)

    return results


# ──────────────────────────────────────────────────────────
# Random 15% Baseline
# ──────────────────────────────────────────────────────────

def run_random_subset(doc_ids: List[str], doc_embeddings: np.ndarray,
                      query_ids: List[str], query_embeddings: np.ndarray,
                      expected_ids_list: List[List[str]],
                      subset_fraction: float = 0.15,
                      top_k: int = 5, seed: int = 42) -> List[Dict]:
    """Run retrieval on a random subset of the corpus."""
    import faiss

    n = len(doc_ids)
    subset_size = max(10, int(n * subset_fraction))
    rng = np.random.RandomState(seed)
    indices = sorted(rng.choice(n, size=subset_size, replace=False).tolist())

    subset_ids = [doc_ids[i] for i in indices]
    subset_vecs = doc_embeddings[indices].astype("float32")

    dim = subset_vecs.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(subset_vecs)

    print(f"[RANDOM-{subset_fraction*100:.0f}%] FAISS index: {subset_size:,} / {n:,} docs")

    results = []
    for i in tqdm(range(len(query_ids)), desc=f"Random {subset_fraction*100:.0f}%"):
        start = time.time()
        qvec = query_embeddings[i].reshape(1, -1).astype("float32")
        distances, faiss_ids = index.search(qvec, top_k)
        latency_ms = (time.time() - start) * 1000

        retrieved_ids = [subset_ids[j] for j in faiss_ids[0] if j >= 0]
        ranking = compute_ranking_metrics(retrieved_ids, expected_ids_list[i], k=top_k)

        row = {
            "query_num": i + 1,
            "query_id": query_ids[i],
            "query_text": "",  # trimmed for perf
            "latency_ms": latency_ms,
            "source": f"random_{int(subset_fraction*100)}pct",
            "variant": f"random_{int(subset_fraction*100)}pct",
            "served_locally": True,
        }
        if ranking:
            row.update(ranking)
        results.append(row)

    return results


# ──────────────────────────────────────────────────────────
# External Retriever Baseline
# ──────────────────────────────────────────────────────────

def run_retriever(model_name: str,
                  doc_ids: List[str], doc_texts: List[str],
                  query_ids: List[str], query_texts: List[str],
                  expected_ids_list: List[List[str]],
                  workload_dir: Path,
                  top_k: int = 5) -> List[Dict]:
    """Run a full dense retrieval baseline with any SentenceTransformer model."""
    import faiss

    # Encode corpus
    corpus_embeddings = load_corpus_embeddings(workload_dir, model_name, doc_texts, prefix="passage: ")
    # Encode queries
    query_prefix = "query: " if ("e5" in model_name.lower() or "intfloat" in model_name.lower()) else ""
    query_embeddings = encode_queries(query_texts, model_name, prefix=query_prefix)

    dim = corpus_embeddings.shape[1]
    assert query_embeddings.shape[1] == dim, (
        f"Dimension mismatch: corpus={dim}, query={query_embeddings.shape[1]}"
    )

    # Build FAISS index
    vecs = corpus_embeddings.astype("float32")
    index = faiss.IndexFlatL2(dim)
    index.add(vecs)
    print(f"[RETRIEVER] {model_name}: FAISS index with {len(doc_ids):,} docs, dim={dim}")

    results = []
    for i in tqdm(range(len(query_ids)), desc=f"Retriever {model_name.split('/')[-1]}"):
        start = time.time()
        qvec = query_embeddings[i].reshape(1, -1).astype("float32")
        distances, faiss_ids = index.search(qvec, top_k)
        latency_ms = (time.time() - start) * 1000

        retrieved_ids = [doc_ids[j] for j in faiss_ids[0] if j >= 0]
        ranking = compute_ranking_metrics(retrieved_ids, expected_ids_list[i], k=top_k)

        safe_name = model_name.replace("/", "_")
        row = {
            "query_num": i + 1,
            "query_id": query_ids[i],
            "query_text": query_texts[i][:80],
            "latency_ms": latency_ms,
            "source": f"retriever_{safe_name}",
            "variant": f"retriever_{safe_name}",
            "served_locally": True,
        }
        if ranking:
            row.update(ranking)
        results.append(row)

    return results


# ──────────────────────────────────────────────────────────
# Results saving
# ──────────────────────────────────────────────────────────

def save_results(results: List[Dict], output_dir: Path, method_name: str,
                 workload_name: str, extra_config: dict = None):
    """Save baseline results in same format as benchmark.py."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = summarize_query_metrics(results)

    # Latency stats
    latencies = [float(r["latency_ms"]) for r in results if r.get("latency_ms") is not None]
    if latencies:
        sorted_lat = sorted(latencies)
        metrics["avg_latency"] = sum(latencies) / len(latencies)
        metrics["p50_latency"] = sorted_lat[len(sorted_lat) // 2]
        metrics["p95_latency"] = sorted_lat[int(len(latencies) * 0.95)]
        metrics["total_queries"] = len(latencies)

    output = {
        "config": {
            "method": method_name,
            "workload": workload_name,
            "top_k": 5,
            "extra": extra_config or {},
            "timestamp": time.time(),
        },
        "summary": metrics,
        "per_query": results,
    }

    results_path = output_dir / "results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    # Print summary
    print(f"\n{'='*60}")
    print(f"RESULTS: {method_name} on {workload_name}")
    print(f"{'='*60}")
    print(f"  Queries:           {metrics.get('total_queries', len(results)):,}")
    print(f"  nDCG@5:            {metrics.get('mean_ndcg_at_k', 'N/A'):.4f}" if isinstance(metrics.get('mean_ndcg_at_k'), float) else f"  nDCG@5:            N/A")
    print(f"  MRR@5:             {metrics.get('mean_mrr_at_k', 'N/A'):.4f}" if isinstance(metrics.get('mean_mrr_at_k'), float) else f"  MRR@5:             N/A")
    print(f"  Recall@5:          {metrics.get('mean_recall_at_k', 'N/A'):.4f}" if isinstance(metrics.get('mean_recall_at_k'), float) else f"  Recall@5:          N/A")
    print(f"  Avg latency:       {metrics.get('avg_latency', 0):.2f} ms")
    print(f"  Saved to:          {results_path}")
    print(f"{'='*60}")

    return metrics


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

WORKLOADS_DIR = PROJECT_ROOT / "benchmark" / "workloads"
RESULTS_DIR = PROJECT_ROOT / "benchmark" / "results"

RETRIEVER_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/multi-qa-mpnet-base-dot-v1",
]

# Our system model — used for Random 15% baseline embeddings
SYSTEM_MODEL = "intfloat/e5-base-v2"


def discover_workloads() -> Dict[str, Path]:
    """Find all workloads with corpus.jsonl + any manifest."""
    workloads = {}
    for corpus_path in WORKLOADS_DIR.rglob("corpus.jsonl"):
        workload_dir = corpus_path.parent
        manifest = None
        for name in ("session_manifest.jsonl", "queries_manifest.jsonl"):
            candidate = workload_dir / name
            if candidate.exists():
                manifest = candidate
                break
        if manifest:
            rel = workload_dir.relative_to(WORKLOADS_DIR)
            key = str(rel).replace("\\", "/")
            workloads[key] = workload_dir
    return workloads


def find_manifest(workload_dir: Path) -> Path:
    """Find the manifest file in a workload directory."""
    for name in ("session_manifest.jsonl", "queries_manifest.jsonl"):
        candidate = workload_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No manifest found in {workload_dir}")


def run_single(method: str, workload_key: str, workload_dir: Path,
               model_name: str = None, subset_fraction: float = 0.15):
    """Run a single baseline method on a single workload."""
    # Load data
    doc_ids, doc_texts = load_corpus(workload_dir)
    manifest = find_manifest(workload_dir)
    query_ids, query_texts, expected_ids_list, metadata = load_queries(manifest)

    # Filter out queries with no ground truth for eval
    has_gt = [i for i in range(len(query_ids)) if expected_ids_list[i]]
    if not has_gt:
        print(f"[WARN] No ground-truth queries in {workload_key}, skipping eval")
        return None

    # Run method
    if method == "bm25":
        results = run_bm25(doc_ids, doc_texts, query_ids, query_texts,
                          expected_ids_list, top_k=5)
        method_name = "bm25"

    elif method == "random_15pct":
        # Need corpus embeddings for random subset
        corpus_embs = load_corpus_embeddings(workload_dir, SYSTEM_MODEL, doc_texts, prefix="passage: ")
        query_embs = encode_queries(query_texts, SYSTEM_MODEL, prefix="query: ")
        results = run_random_subset(doc_ids, corpus_embs, query_ids, query_embs,
                                   expected_ids_list, subset_fraction=subset_fraction)
        method_name = f"random_{int(subset_fraction*100)}pct"

    elif method == "retriever":
        if not model_name:
            raise ValueError("--model required for retriever method")
        results = run_retriever(model_name, doc_ids, doc_texts,
                               query_ids, query_texts, expected_ids_list,
                               workload_dir, top_k=5)
        method_name = f"retriever_{model_name.replace('/', '_')}"

    else:
        raise ValueError(f"Unknown method: {method}")

    # Save
    output_dir = RESULTS_DIR / "baselines" / method_name / workload_key.replace("/", "_")
    metrics = save_results(results, output_dir, method_name, workload_key,
                          extra_config={"model": model_name} if model_name else {})
    return metrics


def run_all():
    """Run all baselines on all workloads."""
    workloads = discover_workloads()
    print(f"\nDiscovered {len(workloads)} workloads:")
    for k, v in workloads.items():
        print(f"  {k}: {v}")

    all_results = {}

    for wkey, wdir in workloads.items():
        print(f"\n\n{'#'*70}")
        print(f"# WORKLOAD: {wkey}")
        print(f"{'#'*70}")

        # 1. BM25
        print(f"\n--- BM25 on {wkey} ---")
        m = run_single("bm25", wkey, wdir)
        if m:
            all_results[f"bm25/{wkey}"] = m

        # 2. Random 15%
        print(f"\n--- Random 15% on {wkey} ---")
        m = run_single("random_15pct", wkey, wdir, subset_fraction=0.15)
        if m:
            all_results[f"random_15pct/{wkey}"] = m

        # 3. External retrievers
        for model in RETRIEVER_MODELS:
            safe_name = model.split("/")[-1]
            print(f"\n--- Retriever {safe_name} on {wkey} ---")
            try:
                m = run_single("retriever", wkey, wdir, model_name=model)
                if m:
                    all_results[f"retriever_{safe_name}/{wkey}"] = m
            except Exception as e:
                print(f"[ERROR] {model} on {wkey}: {e}")

    # Save master summary
    summary_path = RESULTS_DIR / "baselines" / "master_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n\nMaster summary saved to {summary_path}")
    print(f"Total runs: {len(all_results)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run fair baselines for CLEF 2026")
    parser.add_argument("--method", default="all",
                       choices=["bm25", "random_15pct", "retriever", "all"],
                       help="Baseline method to run")
    parser.add_argument("--model", default=None,
                       help="Model name for retriever method")
    parser.add_argument("--workload", default="all",
                       help="Workload key (e.g., qrecc, beir/nfcorpus) or 'all'")
    parser.add_argument("--subset-fraction", type=float, default=0.15,
                       help="Fraction for random subset baseline")

    args = parser.parse_args()

    if args.method == "all" or args.workload == "all":
        run_all()
    else:
        workloads = discover_workloads()
        if args.workload not in workloads:
            print(f"Available workloads: {list(workloads.keys())}")
            sys.exit(1)
        run_single(args.method, args.workload, workloads[args.workload],
                  model_name=args.model, subset_fraction=args.subset_fraction)
