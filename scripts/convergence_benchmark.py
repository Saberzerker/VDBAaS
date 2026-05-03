#!/usr/bin/env python
"""
Multi-pass convergence benchmark — in-process.

Runs NFCorpus benchmark 3 times WITHOUT resetting Tier 2 dynamic data.
Pass 1: cold start (Tier 2 empty)
Pass 2: Tier 2 from pass 1 retained
Pass 3: Tier 2 from pass 2 retained

Usage:
    $env:PYTHONIOENCODING="utf-8"
    python scripts/convergence_benchmark.py --passes 3 --variant parallel_hybrid
"""

import sys
import json
import time
import shutil
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Suppress noisy logs during benchmark
logging.basicConfig(level=logging.WARNING)

import numpy as np
import faiss


def count_dynamic_vectors(dynamic_dir: Path) -> int:
    """Count vectors in dynamic FAISS index."""
    index_file = dynamic_dir / "dynamic.index"
    if not index_file.exists():
        return 0
    try:
        idx = faiss.read_index(str(index_file))
        return idx.ntotal
    except Exception:
        return 0


def clear_dynamic_data(dynamic_dir: Path):
    """Delete all dynamic Tier 2 data files."""
    if dynamic_dir.exists():
        for f in dynamic_dir.glob("*"):
            f.unlink()
        print(f"[CONV] Tier 2 cleared: {dynamic_dir}")


def run_single_pass(
    variant: str,
    manifest_path: str,
    collection_name: str,
    top_k: int,
    pass_num: int,
    output_base: Path,
    dynamic_dir: Path,
    clean_dynamic: bool = False,
) -> Optional[dict]:
    """Run a single benchmark pass in-process."""
    from benchmark.benchmark import HybridVDBBenchmark

    print(f"\n{'='*70}")
    print(f"  PASS {pass_num} {'(COLD START)' if clean_dynamic else '(WARM — Tier 2 retained)'}")
    print(f"{'='*70}")

    # Clear dynamic data only on first pass
    if clean_dynamic:
        clear_dynamic_data(dynamic_dir)

    t2_before = count_dynamic_vectors(dynamic_dir)
    print(f"[CONV] Tier 2 vectors at start: {t2_before}")

    # Run benchmark
    start = time.time()
    try:
        bench = HybridVDBBenchmark(
            manifest_file=str(manifest_path),
            top_k=top_k,
            variant=variant,
            collection_name=collection_name,
        )
        bench.run()
    except Exception as e:
        print(f"[CONV] PASS {pass_num} FAILED: {e}")
        import traceback
        traceback.print_exc()
        return None

    elapsed = time.time() - start
    t2_after = count_dynamic_vectors(dynamic_dir)

    # Extract results from benchmark object
    summary = bench.results.get("summary", {})
    pass_result = {
        "pass": pass_num,
        "cold_start": clean_dynamic,
        "tier2_vectors_before": t2_before,
        "tier2_vectors_after": t2_after,
        "ndcg_at_10": summary.get("mean_ndcg_at_k"),
        "mrr_at_10": summary.get("mean_mrr_at_k"),
        "recall_at_10": summary.get("mean_recall_at_k"),
        "local_hit_rate": summary.get("local_hit_rate"),
        "cloud_hit_rate": summary.get("tier3_hit_rate"),
        "avg_latency_ms": summary.get("avg_latency"),
        "total_queries": summary.get("total_queries"),
        "dynamic_admissions": summary.get("dynamic_admissions_total"),
        "prediction_accuracy": summary.get("prediction_accuracy"),
        "calibration_cold": summary.get("calibration_cold_queries"),
        "calibration_warmup": summary.get("calibration_warmup_queries"),
        "calibration_steady": summary.get("calibration_steady_queries"),
        "wall_time_s": round(elapsed, 1),
    }

    # Save pass results
    pass_dir = output_base / f"pass_{pass_num}"
    pass_dir.mkdir(parents=True, exist_ok=True)
    with open(pass_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(bench.results, f, indent=2, default=str)

    print(f"\n[CONV] PASS {pass_num} RESULTS:")
    print(f"  nDCG@10:       {pass_result['ndcg_at_10']}")
    print(f"  MRR@10:        {pass_result['mrr_at_10']}")
    print(f"  Recall@10:     {pass_result['recall_at_10']}")
    print(f"  Local hit:     {pass_result['local_hit_rate']}")
    print(f"  Avg latency:   {pass_result['avg_latency_ms']}ms")
    print(f"  T2 admissions: {pass_result['dynamic_admissions']}")
    print(f"  Tier 2:        {t2_before} -> {t2_after}")
    print(f"  Wall time:     {elapsed:.1f}s")

    return pass_result


def main():
    parser = argparse.ArgumentParser(description="Multi-pass convergence benchmark")
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--variant", type=str, default="parallel_hybrid")
    parser.add_argument("--manifest", type=str,
                        default="benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl")
    parser.add_argument("--collection", type=str, default="hybrid_vdb_beir_nfcorpus")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    manifest_path = PROJECT_ROOT / args.manifest
    if not manifest_path.exists():
        print(f"[CONV] ERROR: Manifest not found: {manifest_path}")
        sys.exit(1)

    from benchmark.workload_utils import resolve_workload_dir, derive_local_data_dirs
    workload_dir = resolve_workload_dir(manifest_file=str(manifest_path))
    _, dynamic_dir = derive_local_data_dirs(workload_dir)
    dynamic_dir = Path(dynamic_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_base = PROJECT_ROOT / "benchmark" / "results" / f"convergence_{timestamp}"
    output_base.mkdir(parents=True, exist_ok=True)

    print(f"[CONV] Dynamic dir: {dynamic_dir}")
    print(f"[CONV] Manifest:    {manifest_path}")
    print(f"[CONV] Collection:  {args.collection}")
    print(f"[CONV] Variant:     {args.variant}")
    print(f"[CONV] Passes:      {args.passes}")
    print(f"[CONV] Output:      {output_base}")

    all_results = []
    for pass_num in range(1, args.passes + 1):
        result = run_single_pass(
            variant=args.variant,
            manifest_path=str(manifest_path),
            collection_name=args.collection,
            top_k=args.top_k,
            pass_num=pass_num,
            output_base=output_base,
            dynamic_dir=dynamic_dir,
            clean_dynamic=(pass_num == 1),
        )
        if result:
            all_results.append(result)
        else:
            print(f"[CONV] Pass {pass_num} failed — stopping")
            break

    # Save convergence summary
    if all_results:
        summary = {
            "timestamp": datetime.now().isoformat(),
            "variant": args.variant,
            "collection": args.collection,
            "manifest": str(manifest_path),
            "passes": all_results,
        }
        summary_path = output_base / "convergence_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print(f"\n{'='*70}")
        print(f"  CONVERGENCE SUMMARY")
        print(f"{'='*70}")
        print(f"{'Pass':<6} {'nDCG@10':<10} {'MRR@10':<10} {'Local%':<10} {'Latency':<12} {'T2 Start':<10} {'T2 End':<10}")
        print("-" * 68)
        for r in all_results:
            ndcg = r['ndcg_at_10'] or 0
            mrr = r['mrr_at_10'] or 0
            local = r['local_hit_rate'] or 0
            lat = r['avg_latency_ms'] or 0
            t2b = r['tier2_vectors_before'] or 0
            t2e = r['tier2_vectors_after'] or 0
            print(f"{r['pass']:<6} {ndcg:<10.4f} {mrr:<10.4f} "
                  f"{local:<10.4f} {lat:<12.1f} "
                  f"{t2b:<10} {t2e:<10}")

        # Deltas
        if len(all_results) >= 2:
            first = all_results[0]
            last = all_results[-1]
            ndcg_delta = (last["ndcg_at_10"] or 0) - (first["ndcg_at_10"] or 0)
            local_delta = (last["local_hit_rate"] or 0) - (first["local_hit_rate"] or 0)
            latency_delta = (last["avg_latency_ms"] or 0) - (first["avg_latency_ms"] or 0)
            t2_delta = (last["tier2_vectors_after"] or 0) - (first["tier2_vectors_after"] or 0)

            print(f"\n  Delta (Pass 1 -> Pass {len(all_results)}):")
            print(f"    nDCG@10:  {ndcg_delta:+.4f} ({'UP' if ndcg_delta > 0 else 'DOWN' if ndcg_delta < 0 else 'FLAT'})")
            print(f"    Local%:   {local_delta:+.4f} ({'UP' if local_delta > 0 else 'DOWN' if local_delta < 0 else 'FLAT'})")
            print(f"    Latency:  {latency_delta:+.1f}ms ({'DOWN' if latency_delta < 0 else 'UP' if latency_delta > 0 else 'FLAT'})")
            print(f"    Tier 2:   {t2_delta:+d} vectors")

        print(f"\n[CONV] Results: {output_base}")
        print(f"[CONV] Summary: {summary_path}")


if __name__ == "__main__":
    main()
