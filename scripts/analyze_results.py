"""Analyze the latest parallel_hybrid benchmark results."""
import json
from pathlib import Path

result_dir = Path("benchmark/results/trec-covid/full/parallel_hybrid")
with open(result_dir / "results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

pq = data["per_query"]

served_locally = [q for q in pq if q.get("source", "") != "tier3_cloud"]
served_cloud = [q for q in pq if q.get("source", "") == "tier3_cloud"]
print(f"=== ROUTING DECISIONS ===")
print(f"Served locally: {len(served_locally)}/{len(pq)}")
print(f"Served cloud:   {len(served_cloud)}/{len(pq)}")

local_ndcg = [q.get("ndcg_at_k", 0) for q in served_locally if q.get("ndcg_at_k") is not None]
cloud_ndcg = [q.get("ndcg_at_k", 0) for q in served_cloud if q.get("ndcg_at_k") is not None]
if local_ndcg:
    print(f"\nLocal nDCG@10 avg: {sum(local_ndcg)/len(local_ndcg):.3f} ({len(local_ndcg)} queries)")
if cloud_ndcg:
    print(f"Cloud nDCG@10 avg: {sum(cloud_ndcg)/len(cloud_ndcg):.3f} ({len(cloud_ndcg)} queries)")

pred_hits = sum(q.get("tier2_predictive_hits", 0) for q in pq)
react_hits = sum(q.get("tier2_reactive_hits", 0) for q in pq)
print(f"\n=== TIER 2 HIT DECOMPOSITION ===")
print(f"Tier 2 predictive hits (total across all queries): {pred_hits}")
print(f"Tier 2 reactive hits (total across all queries):   {react_hits}")

local_lat = [q["latency_ms"] for q in served_locally]
cloud_lat = [q["latency_ms"] for q in served_cloud]
if local_lat:
    print(f"\n=== LATENCY ===")
    print(f"Local avg: {sum(local_lat)/len(local_lat):.1f}ms")
if cloud_lat:
    print(f"Cloud avg: {sum(cloud_lat)/len(cloud_lat):.1f}ms")

cs = data.get("cache_snapshots", [])
if cs:
    print(f"\n=== CACHE SNAPSHOTS (predictive vs reactive fill) ===")
    for snap in cs:
        print(f"  Q{snap['query_num']:2d}: size={snap['current_size']:4d}, "
              f"predictive={snap.get('predictive_count', 0):3d}, "
              f"reactive={snap.get('reactive_count', 0):3d}")

anc = data.get("anchor_snapshots", [])
if anc:
    print(f"\n=== ANCHOR SNAPSHOTS ===")
    for a in anc:
        print(f"  Q{a['query_num']:2d}: total={a['total_anchors']}, "
              f"predictions={a['active_predictions']}, "
              f"accuracy={a['prediction_accuracy']:.1f}%")

# Per-query detail: show source + nDCG + reranker_relevance for first 15
print(f"\n=== PER-QUERY DETAIL (first 20) ===")
for q in pq[:20]:
    src = q.get("source", "?")
    ndcg = q.get("ndcg_at_k", "N/A")
    ndcg_s = f"{ndcg:.3f}" if isinstance(ndcg, float) else ndcg
    lat = q["latency_ms"]
    t2p = q.get("tier2_predictive_hits", 0)
    t2r = q.get("tier2_reactive_hits", 0)
    print(f"  Q{q['query_num']:2d}: src={src:20s} ndcg={ndcg_s} lat={lat:6.1f}ms "
          f"t2_pred={t2p} t2_react={t2r}")
