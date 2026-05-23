import json, os, numpy as np

base = r'C:\Users\makar\new_vdb_testing\benchmark\results'

# Collect ALL results with nDCG
all_results = []

for root, dirs, files in os.walk(base):
    if 'results.json' in files:
        rpath = os.path.join(root, 'results.json')
        try:
            with open(rpath) as f:
                d = json.load(f)
            s = d.get('summary', {})
            pq = d.get('per_query', [])
            ndcg5 = s.get('mean_ndcg_at_5', s.get('mean_ndcg_at_k', None))
            if ndcg5 is not None and len(pq) > 0:
                lat = s.get('avg_latency', np.mean([q.get('latency_ms', 0) or 0 for q in pq]))
                local = s.get('local_hit_rate', sum(1 for q in pq if q.get('served_locally')) / len(pq))
                dirname = os.path.basename(root)
                all_results.append((dirname, ndcg5, lat, local, len(pq)))
        except:
            pass

# Sort by name
all_results.sort(key=lambda x: x[0])

print("ALL RESULTS WITH nDCG@5")
print("=" * 120)
print(f"{'Directory':60s} | {'nDCG@5':>8s} | {'Latency':>10s} | {'Local%':>7s} | {'Queries':>7s}")
print("-" * 120)
for name, ndcg, lat, local, nq in all_results:
    print(f"{name:60s} | {ndcg:>8.4f} | {lat:>9.1f}ms | {local:>6.1%} | {nq:>7d}")