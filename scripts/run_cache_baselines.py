#!/usr/bin/env python3
"""
True LRU and Frequency Cache Baselines for CLEF 2026.

These baselines simulate different cache policies WITHOUT the anchor system.
They use a bounded local cache that fills over the session, evicting based on
different strategies:

  - true_lru:    Evict least-recently-accessed document (pure recency)
  - freq_cache:  Evict least-frequently-accessed document (popularity)

Both use the same eval framework as the main benchmark.
Both use e5-base-v2 embeddings (same as our system).

Usage:
    python -X utf8 scripts/run_cache_baselines.py --method true_lru --workload qrecc
    python -X utf8 scripts/run_cache_baselines.py --method true_lru --workload qrecc --manifest session_manifest_medium.jsonl
    python -X utf8 scripts/run_cache_baselines.py --method freq_cache --workload qrecc
    python -X utf8 scripts/run_cache_baselines.py --method all --workload all

Author: Dr. Arjun Rao
"""

import sys
import json
import time
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.eval_metrics import compute_ranking_metrics, summarize_query_metrics

SYSTEM_MODEL = "intfloat/e5-base-v2"
WORKLOADS_DIR = PROJECT_ROOT / "benchmark" / "workloads"
RESULTS_DIR = PROJECT_ROOT / "benchmark" / "results"


# ──────────────────────────────────────────────────────────
# Data loading (shared with run_baselines.py)
# ──────────────────────────────────────────────────────────

def load_corpus(workload_dir: Path) -> Tuple[List[str], List[str]]:
    doc_ids, texts = [], []
    with open(workload_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            doc_ids.append(str(doc["doc_id"]))
            parts = []
            if doc.get("title"):
                parts.append(doc["title"])
            if doc.get("text"):
                parts.append(doc["text"])
            texts.append(" ".join(parts))
    print(f"[CORPUS] {len(doc_ids):,} docs from {workload_dir.name}")
    return doc_ids, texts


def find_manifest(workload_dir: Path, manifest_name: Optional[str] = None) -> Path:
    """Find a manifest file in the workload directory.
    
    If manifest_name is given (e.g. 'session_manifest_medium.jsonl'),
    use it directly. Otherwise fall back to the default search order.
    """
    if manifest_name:
        candidate = workload_dir / manifest_name
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Manifest '{manifest_name}' not found in {workload_dir}")
    for name in ("session_manifest.jsonl", "queries_manifest.jsonl"):
        candidate = workload_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No manifest in {workload_dir}")


def load_queries(manifest_path: Path):
    query_ids, query_texts, expected_ids_list, metadata_list = [], [], [], []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            query_ids.append(str(r.get("query_id", f"q_{len(query_ids)}")))
            query_texts.append(str(r.get("payload") or r.get("text", "")))
            expected_ids_list.append([str(e) for e in r.get("expected_ids", [])])
            metadata_list.append(dict(r.get("metadata", {})))
    print(f"[QUERIES] {len(query_ids):,} queries from {manifest_path.name}")
    return query_ids, query_texts, expected_ids_list, metadata_list


def load_embeddings(workload_dir: Path, texts: List[str], prefix: str = "passage: ") -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    cache_path = workload_dir / f"embeddings_{SYSTEM_MODEL.replace('/', '_')}.npy"
    if cache_path.exists():
        embs = np.load(str(cache_path))
        if embs.shape[0] == len(texts):
            return embs
    print(f"[EMBED] Encoding {len(texts):,} docs with {SYSTEM_MODEL}...")
    model = SentenceTransformer(SYSTEM_MODEL)
    prefixed = [f"{prefix}{t}" for t in texts]
    embs = model.encode(prefixed, batch_size=128, show_progress_bar=True,
                        convert_to_numpy=True, normalize_embeddings=True)
    np.save(str(cache_path), embs)
    return embs


def encode_queries(query_texts: List[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(SYSTEM_MODEL)
    prefixed = [f"query: {t}" for t in query_texts]
    return model.encode(prefixed, batch_size=128, show_progress_bar=True,
                        convert_to_numpy=True, normalize_embeddings=True)


# ──────────────────────────────────────────────────────────
# Bounded Cache Simulator
# ──────────────────────────────────────────────────────────

class BoundedCache:
    """Simulates a bounded local cache with configurable eviction policy.

    Per our three-tier architecture:
      - Tier 1 (permanent): always present, never evicted (seeded via k-means)
      - Tier 2 (dynamic): bounded cache, fills from cloud results, evicts by policy

    This simulates Tier 2 only. Tier 1 is the seeded centroids.
    For a true baseline, we seed Tier 1 with random docs (not k-means)
    and fill Tier 2 with the eviction policy.
    """

    def __init__(self, capacity: int, policy: str,
                 tier1_ids: List[str], tier1_vecs: np.ndarray,
                 all_ids: List[str], all_vecs: np.ndarray):
        """
        Args:
            capacity: Tier 2 max capacity
            policy: "lru" or "freq"
            tier1_ids: Tier 1 permanent document IDs
            tier1_vecs: Tier 1 permanent vectors
            all_ids: Full corpus IDs
            all_vecs: Full corpus vectors
        """
        self.policy = policy
        self.capacity = capacity
        self.all_ids = all_ids
        self.all_vecs = all_vecs
        self.id_to_idx = {did: i for i, did in enumerate(all_ids)}

        # Tier 1 (permanent)
        self.tier1_ids = set(tier1_ids)
        import faiss
        self.tier1_index = faiss.IndexFlatL2(tier1_vecs.shape[1])
        self.tier1_index.add(tier1_vecs.astype("float32"))
        self.tier1_id_list = tier1_ids

        # Tier 2 (dynamic cache)
        self.tier2_ids = []          # ordered list of cached doc IDs
        self.tier2_vecs = []         # aligned vectors
        self.tier2_index = None      # FAISS index (rebuilt on changes)
        self.tier2_dirty = False     # needs rebuild

        # Eviction metadata
        self.access_time = {}        # doc_id -> last access query number
        self.access_count = defaultdict(int)  # doc_id -> total accesses
        self.query_num = 0

    def _rebuild_tier2_index(self):
        """Rebuild FAISS index for Tier 2."""
        import faiss
        if not self.tier2_vecs:
            self.tier2_index = None
            return
        vecs = np.vstack(self.tier2_vecs).astype("float32")
        self.tier2_index = faiss.IndexFlatL2(vecs.shape[1])
        self.tier2_index.add(vecs)
        self.tier2_dirty = False

    def _evict_one(self) -> Optional[str]:
        """Evict one document based on policy."""
        if not self.tier2_ids:
            return None

        if self.policy == "lru":
            # Evict the doc with oldest access time
            oldest_id = min(self.tier2_ids, key=lambda d: self.access_time.get(d, 0))
        elif self.policy == "freq":
            # Evict the doc with fewest accesses
            oldest_id = min(self.tier2_ids, key=lambda d: self.access_count.get(d, 0))
        else:
            raise ValueError(f"Unknown policy: {self.policy}")

        idx = self.tier2_ids.index(oldest_id)
        self.tier2_ids.pop(idx)
        self.tier2_vecs.pop(idx)
        self.tier2_dirty = True
        return oldest_id

    def admit(self, doc_id: str):
        """Admit a document to Tier 2 cache (from cloud result)."""
        if doc_id in self.tier1_ids:
            return  # Already in Tier 1
        if doc_id in set(self.tier2_ids):
            # Already in Tier 2, just update access
            self.access_time[doc_id] = self.query_num
            self.access_count[doc_id] += 1
            return

        # Evict if at capacity
        while len(self.tier2_ids) >= self.capacity:
            self._evict_one()

        # Add to cache
        vec_idx = self.id_to_idx.get(doc_id)
        if vec_idx is None:
            return
        self.tier2_ids.append(doc_id)
        self.tier2_vecs.append(self.all_vecs[vec_idx].copy())
        self.access_time[doc_id] = self.query_num
        self.access_count[doc_id] += 1
        self.tier2_dirty = True

    def search(self, query_vec: np.ndarray, k: int = 5) -> Tuple[List[str], float]:
        """Search Tier 1 + Tier 2, return top-k IDs and latency."""
        import faiss
        start = time.time()

        all_results = {}  # doc_id -> distance

        # Search Tier 1
        if self.tier1_index is not None:
            q = query_vec.reshape(1, -1).astype("float32")
            dists, idxs = self.tier1_index.search(q, k)
            for d, i in zip(dists[0], idxs[0]):
                if i >= 0 and i < len(self.tier1_id_list):
                    all_results[self.tier1_id_list[i]] = float(d)

        # Search Tier 2
        if self.tier2_dirty and len(self.tier2_vecs) > 0:
            self._rebuild_tier2_index()

        if self.tier2_index is not None:
            q = query_vec.reshape(1, -1).astype("float32")
            n_search = min(k, len(self.tier2_ids))
            if n_search > 0:
                dists, idxs = self.tier2_index.search(q, n_search)
                for d, i in zip(dists[0], idxs[0]):
                    if i >= 0 and i < len(self.tier2_ids):
                        all_results[self.tier2_ids[i]] = float(d)

        # Merge and sort
        sorted_ids = sorted(all_results.keys(), key=lambda d: all_results[d])[:k]
        latency_ms = (time.time() - start) * 1000

        return sorted_ids, latency_ms


# ──────────────────────────────────────────────────────────
# Run simulation
# ──────────────────────────────────────────────────────────

def run_simulation(method: str, workload_dir: Path, top_k: int = 5,
                   manifest_name: Optional[str] = None):
    """Run a cache baseline simulation on a workload."""
    import faiss

    doc_ids, doc_texts = load_corpus(workload_dir)
    manifest = find_manifest(workload_dir, manifest_name)
    query_ids, query_texts, expected_ids_list, metadata = load_queries(manifest)

    # Load corpus embeddings
    corpus_embs = load_embeddings(workload_dir, doc_texts)
    query_embs = encode_queries(query_texts)

    # Load metadata for tier sizing
    meta_path = workload_dir / "metadata.json"
    corpus_count = len(doc_ids)
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            corpus_count = meta.get("corpus_count", corpus_count)

    # Tier sizing (matches benchmark.py: 1% T1, 5% T2)
    tier1_size = max(10, int(corpus_count * 0.01))
    tier2_capacity = max(50, int(corpus_count * 0.05))
    total_capacity = tier1_size + tier2_capacity
    coverage_pct = total_capacity / corpus_count * 100

    print(f"\n[CACHE-{method.upper()}] Tier1={tier1_size}, Tier2={tier2_capacity}, "
          f"Total={total_capacity} ({coverage_pct:.1f}% of {corpus_count})")

    # Seed Tier 1 with random docs (not k-means, for fair baseline)
    rng = np.random.default_rng(42)
    t1_indices = sorted(rng.choice(corpus_count, size=tier1_size, replace=False).tolist())
    t1_ids = [doc_ids[i] for i in t1_indices]
    t1_vecs = corpus_embs[t1_indices]

    # Initialize cache
    policy = "lru" if method == "true_lru" else "freq"
    cache = BoundedCache(
        capacity=tier2_capacity,
        policy=policy,
        tier1_ids=t1_ids,
        tier1_vecs=t1_vecs,
        all_ids=doc_ids,
        all_vecs=corpus_embs,
    )

    # Also build cloud FAISS index (full corpus) for "cloud retrieval"
    cloud_index = faiss.IndexFlatL2(corpus_embs.shape[1])
    cloud_index.add(corpus_embs.astype("float32"))

    results = []
    cloud_admissions = 0

    for i in tqdm(range(len(query_ids)), desc=f"{method}"):
        cache.query_num = i

        # Search local cache first
        local_ids, local_latency = cache.search(query_embs[i], k=top_k)

        # Simulate cloud retrieval for admission (every query gets cloud result)
        qvec = query_embs[i].reshape(1, -1).astype("float32")
        cloud_dists, cloud_idxs = cloud_index.search(qvec, top_k)
        cloud_ids = [doc_ids[j] for j in cloud_idxs[0] if j >= 0]
        cloud_latency = 250.0  # Simulated cloud latency (ms)

        # Admit cloud results to cache (simulates reactive caching)
        for cid in cloud_ids:
            cache.admit(cid)
            cloud_admissions += 1

        # For this baseline: always serve from local cache (measure local quality)
        # This shows what local quality would be with this caching strategy
        ranking = compute_ranking_metrics(local_ids, expected_ids_list[i], k=top_k)

        row = {
            "query_num": i + 1,
            "query_id": query_ids[i],
            "query_text": query_texts[i][:80],
            "latency_ms": local_latency,
            "source": method,
            "variant": method,
            "served_locally": True,
            "cache_size": len(cache.tier2_ids),
            "cache_capacity": tier2_capacity,
        }
        if ranking:
            row.update(ranking)
        results.append(row)

    print(f"\n[CACHE-{method.upper()}] Cloud admissions: {cloud_admissions:,}")
    print(f"[CACHE-{method.upper()}] Final cache size: {len(cache.tier2_ids)}")
    return results


# ──────────────────────────────────────────────────────────
# Results
# ──────────────────────────────────────────────────────────

def save_results(results, output_dir, method, workload_name):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = summarize_query_metrics(results)
    latencies = [float(r["latency_ms"]) for r in results if r.get("latency_ms")]
    if latencies:
        sorted_lat = sorted(latencies)
        metrics["avg_latency"] = sum(latencies) / len(latencies)
        metrics["p50_latency"] = sorted_lat[len(sorted_lat) // 2]
        metrics["total_queries"] = len(latencies)

    output = {
        "config": {"method": method, "workload": workload_name, "top_k": 5},
        "summary": metrics,
        "per_query": results,
    }
    path = output_dir / "results.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"RESULTS: {method} on {workload_name}")
    print(f"{'='*60}")
    ndcg = metrics.get('mean_ndcg_at_k')
    print(f"  nDCG@5:  {ndcg:.4f}" if isinstance(ndcg, float) else f"  nDCG@5:  N/A")
    mrr = metrics.get('mean_mrr_at_k')
    print(f"  MRR@5:   {mrr:.4f}" if isinstance(mrr, float) else f"  MRR@5:   N/A")
    rec = metrics.get('mean_recall_at_k')
    print(f"  Recall:  {rec:.4f}" if isinstance(rec, float) else f"  Recall:  N/A")
    print(f"  Avg lat: {metrics.get('avg_latency', 0):.2f} ms")
    print(f"  Saved:   {path}")
    return metrics


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────

def discover_workloads():
    workloads = {}
    for corpus_path in WORKLOADS_DIR.rglob("corpus.jsonl"):
        wdir = corpus_path.parent
        manifest = None
        for name in ("session_manifest.jsonl", "queries_manifest.jsonl"):
            candidate = wdir / name
            if candidate.exists():
                manifest = candidate
                break
        if manifest:
            key = str(wdir.relative_to(WORKLOADS_DIR)).replace("\\", "/")
            workloads[key] = wdir
    return workloads


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run cache baselines")
    parser.add_argument("--method", choices=["true_lru", "freq_cache", "all"],
                       default="all")
    parser.add_argument("--workload", default="all")
    parser.add_argument("--manifest", default=None,
                        help="Manifest filename in workload dir (e.g. session_manifest_medium.jsonl)")
    args = parser.parse_args()

    workloads = discover_workloads()
    methods = ["true_lru", "freq_cache"] if args.method == "all" else [args.method]
    targets = list(workloads.keys()) if args.workload == "all" else [args.workload]

    all_results = {}
    for method in methods:
        for wkey in targets:
            if wkey not in workloads:
                print(f"Unknown workload: {wkey}")
                continue
            print(f"\n{'#'*70}")
            print(f"# {method} on {wkey}")
            print(f"{'#'*70}")
            results = run_simulation(method, workloads[wkey], manifest_name=args.manifest)
            out_dir = RESULTS_DIR / "baselines" / method / wkey.replace("/", "_")
            m = save_results(results, out_dir, method, wkey)
            all_results[f"{method}/{wkey}"] = m

    if len(all_results) > 1:
        summary_path = RESULTS_DIR / "baselines" / "cache_baselines_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nSummary saved to {summary_path}")
