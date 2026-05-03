"""
Run T1+cloud benchmark (T2 disabled).
Patches search_dynamic to return empty — isolates T1 quality.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
import json
from benchmark.benchmark import HybridVDBBenchmark


def run_t1_cloud(corpus: str, manifest: str, collection: str):
    """Run parallel_hybrid with T2 search disabled."""

    bench = HybridVDBBenchmark(
        manifest_file=manifest,
        variant="parallel_hybrid",
        collection_name=collection,
    )

    # Monkey-patch initialize_vdb_system to neuter T2
    original_init = bench.initialize_vdb_system

    def patched_init():
        original_init()
        # Patch search_dynamic to always return empty results
        # per T2 disable — isolates T1+T3 quality
        bench.local_vdb.search_dynamic = lambda query_vector, k: ([], [])
        # Also clear any existing T2 vectors
        bench.local_vdb.dynamic_layer = None
        print("[T1+CLOUD] Patched: search_dynamic returns empty, T2 disabled")

    bench.initialize_vdb_system = patched_init

    # Run
    bench.run()

    # Save to t1_plus_cloud directory
    results_dir = Path("benchmark/results") / corpus / "full" / "t1_plus_cloud"
    results_dir.mkdir(parents=True, exist_ok=True)

    bench.results["variant_override"] = "t1_plus_cloud"

    out_file = results_dir / "results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(bench.results, f, indent=2, default=str)
    print(f"[T1+CLOUD] Results saved to {out_file}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", choices=["nfcorpus", "scifact", "trec-covid"], required=True)
    args = parser.parse_args()

    manifests = {
        "nfcorpus": "benchmark/workloads/beir/nfcorpus/queries_manifest.jsonl",
        "scifact": "benchmark/workloads/beir/scifact/queries_manifest.jsonl",
        "trec-covid": "benchmark/workloads/beir/trec-covid/queries_manifest.jsonl",
    }
    collections = {
        "nfcorpus": "hybrid_vdb_beir_nfcorpus",
        "scifact": "hybrid_vdb_beir_scifact",
        "trec-covid": "hybrid_vdb_beir_scifact",
    }

    run_t1_cloud(
        corpus=args.corpus,
        manifest=manifests[args.corpus],
        collection=collections[args.corpus],
    )
