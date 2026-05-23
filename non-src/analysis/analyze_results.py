import json, os, numpy as np

base = r'C:\Users\makar\new_vdb_testing\benchmark\results\validation'

variants_new = {
    'qrecc_cloud_only_quick': 'cloud_only',
    'qrecc_true_lru_quick': 'true_lru',
    'qrecc_reactive_cache_quick': 'reactive_cache',
    'qrecc_full_hybrid_quick': 'full_hybrid',
    'qrecc_parallel_hybrid_quick': 'parallel_hybrid',
}

print("=" * 110)
print("QReCC COLD-START RESULTS (release-04, gate=0.9) WITH nDCG")
print("=" * 110)
header = f"{'Variant':20s} | {'nDCG@5':>8s} | {'nDCG@1':>8s} | {'MRR@5':>8s} | {'Recall@5':>8s} | {'Latency':>8s} | {'Local%':>7s} | {'T2 Fill':>8s}"
print(header)
print("-" * 110)

for dirname, label in variants_new.items():
    rpath = os.path.join(base, dirname, 'results.json')
    if not os.path.exists(rpath):
        print(f"{label:20s} | NO FILE")
        continue
    with open(rpath) as f:
        d = json.load(f)
    s = d.get('summary', {})
    pq = d.get('per_query', [])

    ndcg5 = s.get('mean_ndcg_at_5', s.get('mean_ndcg_at_k', 'N/A'))
    ndcg1 = s.get('mean_ndcg_at_1', 'N/A')
    mrr5 = s.get('mean_mrr_at_k', s.get('mean_mrr_at_5', 'N/A'))
    recall5 = s.get('mean_recall_at_k', s.get('mean_recall_at_5', 'N/A'))

    if pq:
        lat = np.mean([q.get('latency_ms', 0) or 0 for q in pq])
        local = sum(1 for q in pq if q.get('served_locally')) / len(pq)
        t2_end = pq[-1].get('dynamic_size_after', 0)
        t2_cap = pq[-1].get('dynamic_capacity', 0)
        t2_fill = f"{t2_end}/{t2_cap}" if t2_cap else "N/A"
    else:
        lat = 0
        local = 0
        t2_fill = "N/A"

    ndcg5_s = f"{ndcg5:.4f}" if isinstance(ndcg5, (int, float)) else str(ndcg5)
    ndcg1_s = f"{ndcg1:.4f}" if isinstance(ndcg1, (int, float)) else str(ndcg1)
    mrr5_s = f"{mrr5:.4f}" if isinstance(mrr5, (int, float)) else str(mrr5)
    recall5_s = f"{recall5:.4f}" if isinstance(recall5, (int, float)) else str(recall5)

    print(f"{label:20s} | {ndcg5_s:>8s} | {ndcg1_s:>8s} | {mrr5_s:>8s} | {recall5_s:>8s} | {lat:>7.1f}ms | {local:>6.1%} | {t2_fill:>8s}")

# Old pre-seeded results
print()
print("=" * 110)
print("QReCC PRE-SEEDED RESULTS (release-03, gate=0.86, May 13th)")
print("=" * 110)
print(header)
print("-" * 110)

old_variants = {
    'qrecc_true_lru': 'true_lru',
    'qrecc_reactive_cache': 'reactive_cache',
    'qrecc_full_hybrid': 'full_hybrid',
}

for dirname, label in old_variants.items():
    rpath = os.path.join(base, dirname, 'results.json')
    if not os.path.exists(rpath):
        print(f"{label:20s} | NO FILE")
        continue
    with open(rpath) as f:
        d = json.load(f)
    s = d.get('summary', {})
    pq = d.get('per_query', [])

    ndcg5 = s.get('mean_ndcg_at_5', s.get('mean_ndcg_at_k', 'N/A'))
    ndcg1 = s.get('mean_ndcg_at_1', 'N/A')
    mrr5 = s.get('mean_mrr_at_k', s.get('mean_mrr_at_5', 'N/A'))
    recall5 = s.get('mean_recall_at_k', s.get('mean_recall_at_5', 'N/A'))

    if pq:
        lat = np.mean([q.get('latency_ms', 0) or 0 for q in pq])
        local = sum(1 for q in pq if q.get('served_locally')) / len(pq)
        t2_end = pq[-1].get('dynamic_size_after', 0)
        t2_cap = pq[-1].get('dynamic_capacity', 0)
        t2_fill = f"{t2_end}/{t2_cap}" if t2_cap else "N/A"
    else:
        lat = 0
        local = 0
        t2_fill = "N/A"

    ndcg5_s = f"{ndcg5:.4f}" if isinstance(ndcg5, (int, float)) else str(ndcg5)
    ndcg1_s = f"{ndcg1:.4f}" if isinstance(ndcg1, (int, float)) else str(ndcg1)
    mrr5_s = f"{mrr5:.4f}" if isinstance(mrr5, (int, float)) else str(mrr5)
    recall5_s = f"{recall5:.4f}" if isinstance(recall5, (int, float)) else str(recall5)

    print(f"{label:20s} | {ndcg5_s:>8s} | {ndcg1_s:>8s} | {mrr5_s:>8s} | {recall5_s:>8s} | {lat:>7.1f}ms | {local:>6.1%} | {t2_fill:>8s}")

# V2 results
print()
print("=" * 110)
print("QReCC V2 RESULTS (May 13th, pre-seeded, gate=0.86)")
print("=" * 110)
v2_path = r'C:\Users\makar\new_vdb_testing\benchmark\results\v2'
v2_variants = ['qrecc_cloud_only', 'qrecc_reactive_cache', 'qrecc_full_hybrid', 'qrecc_parallel_hybrid']

print(f"{'Variant':25s} | {'nDCG@5':>8s} | {'Latency':>8s} | {'Local%':>7s}")
print("-" * 70)

for dirname in v2_variants:
    rpath = os.path.join(v2_path, dirname, 'results.json')
    if not os.path.exists(rpath):
        print(f"{dirname:25s} | NO FILE")
        continue
    with open(rpath) as f:
        d = json.load(f)
    s = d.get('summary', {})
    ndcg = s.get('mean_ndcg_at_5', 'N/A')
    lat = s.get('avg_latency', 'N/A')
    local = s.get('local_hit_rate', 'N/A')
    ndcg_s = f"{ndcg:.4f}" if isinstance(ndcg, (int, float)) else str(ndcg)
    lat_s = f"{lat:.1f}ms" if isinstance(lat, (int, float)) else str(lat)
    local_s = f"{local:.1f}%" if isinstance(local, (int, float)) else str(local)
    print(f"{dirname:25s} | {ndcg_s:>8s} | {lat_s:>8s} | {local_s:>7s}")