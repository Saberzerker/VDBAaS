"""Build clean ablation table from BEIR results — v3 with per-query aggregation."""
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
results_dir = PROJECT / "benchmark" / "results"
datasets = ["nfcorpus", "scifact", "trec-covid"]
variants_order = ["cloud_only", "t1_plus_cloud", "full_hybrid", "parallel_hybrid", "reactive_cache"]


def mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


rows = []
for ds in datasets:
    for var in variants_order:
        rpath = results_dir / ds / "full" / var / "results.json"
        if not rpath.exists():
            print(f"MISSING: {ds}/{var}")
            continue
        with open(rpath) as f:
            data = json.load(f)

        config = data.get("config", {})
        summary = data.get("summary", {})
        per_query = data.get("per_query", [])

        if not per_query:
            print(f"EMPTY per_query: {ds}/{var}")
            continue

        # Per-query metrics → mean
        metrics = {}
        for key in ["ndcg_at_1", "ndcg_at_3", "ndcg_at_5", "ndcg_at_10",
                     "mrr_at_5", "recall_at_5", "recall_at_10"]:
            vals = [q.get(key, 0) for q in per_query if q.get(key) is not None]
            metrics[key] = round(mean(vals), 4)

        latencies = [q["latency_ms"] for q in per_query if q.get("latency_ms") is not None]
        local_served = [q for q in per_query if q.get("served_locally") is True]
        local_pct = round(len(local_served) / len(per_query) * 100, 1) if per_query else 0.0

        row = {
            "dataset": ds,
            "variant": var,
            "gate_threshold": config.get("gate_threshold", "-"),
            "num_queries": len(per_query),
            "ndcg@1": metrics.get("ndcg_at_1", 0),
            "ndcg@3": metrics.get("ndcg_at_3", 0),
            "ndcg@5": metrics.get("ndcg_at_5", 0),
            "ndcg@10": metrics.get("ndcg_at_10", 0),
            "mrr@5": metrics.get("mrr_at_5", 0),
            "recall@5": metrics.get("recall_at_5", 0),
            "recall@10": metrics.get("recall_at_10", 0),
            "local_served_pct": local_pct,
            "mean_latency_ms": round(mean(latencies), 1) if latencies else 0,
            "p50_latency_ms": round(sorted(latencies)[len(latencies) // 2], 1) if latencies else 0,
        }
        rows.append(row)

output = {
    "metadata": {
        "source": "benchmark/results/{dataset}/full/{variant}/results.json",
        "gate_threshold": 0.9,
        "embedding_model": "intfloat/e5-base-v2",
        "top_k": 5,
        "aggregation": "mean of per-query metrics",
        "note": (
            "TREC-COVID cloud_only and t1_plus_cloud show nDCG=0 because "
            "cloud collection was not seeded for this run. "
            "Local variants (full_hybrid, parallel_hybrid, reactive_cache) "
            "are valid — they serve from T1 which was correctly seeded. "
            "Use paper_ablation_tables.json for TREC-COVID cloud baselines "
            "(from older correct run: cloud_only nDCG@5=0.8016)."
        ),
        "missing_variants": ["local_full", "random_3pct", "true_lru", "t1_only"],
    },
    "beir_static_ablation": rows,
}

out_path = results_dir / "ablation_table_v3.json"
with open(out_path, "w") as f:
    json.dump(output, f, indent=2)

print(f"Written {len(rows)} rows to {out_path}\n")
print(f"{'dataset':12s} {'variant':16s} {'nDCG@5':>8s} {'MRR@5':>8s} {'Rec@5':>8s} {'local%':>7s} {'lat_ms':>7s}")
print("-" * 75)
for r in rows:
    print(
        f"{r['dataset']:12s} {r['variant']:16s} "
        f"{r['ndcg@5']:8.4f} {r['mrr@5']:8.4f} "
        f"{r['recall@5']:8.4f} {r['local_served_pct']:6.1f}% "
        f"{r['mean_latency_ms']:6.1f}"
    )
