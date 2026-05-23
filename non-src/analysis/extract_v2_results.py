import json
from pathlib import Path
from statistics import mean

results_dir = Path(r'C:\Users\makar\new_vdb_testing\benchmark\results\v2')
datasets = ['qrecc', 'beir_nfcorpus', 'beir_scifact']
variants = ['cloud_only', 'local_full', 'full_hybrid', 'parallel_hybrid', 'reactive_cache']

table = []
for ds in datasets:
    for var in variants:
        rpath = results_dir / f'{ds}_{var}' / 'results.json'
        if not rpath.exists():
            continue
        data = json.load(open(rpath))
        s = data.get('summary', {})
        pq = data.get('per_query', [])
        lats = [q.get('latency_ms', 0) for q in pq if q.get('latency_ms')]
        avg_lat = mean(lats) if lats else 0
        local_sources = sum(1 for q in pq if q.get('source') in ('tier1_permanent', 'tier2_dynamic'))
        local_pct = local_sources / len(pq) if pq else 0
        row = {
            'dataset': ds, 'variant': var, 'n_queries': len(pq),
            'n_labeled': int(s.get('labeled_queries', 0)),
            'ndcg_at_1': round(s.get('mean_ndcg_at_1', 0) or 0, 4),
            'ndcg_at_3': round(s.get('mean_ndcg_at_3', 0) or 0, 4),
            'ndcg_at_5': round(s.get('mean_ndcg_at_5', 0) or s.get('mean_ndcg_at_k', 0) or 0, 4),
            'ndcg_at_10': round(s.get('mean_ndcg_at_10', 0) or 0, 4),
            'mrr_at_5': round(s.get('mean_mrr_at_5', 0) or s.get('mean_mrr_at_k', 0) or 0, 4),
            'recall_at_5': round(s.get('mean_recall_at_5', 0) or s.get('mean_recall_at_k', 0) or 0, 4),
            'avg_latency_ms': round(avg_lat, 1),
            'local_hit_rate': round(local_pct, 4),
        }
        table.append(row)

out = Path(r'C:\Users\makar\new_vdb_testing\benchmark\results\v2\v2_comparison_table.json')
with open(out, 'w') as f:
    json.dump(table, f, indent=2)
print(f'Saved {len(table)} rows to {out}')

# Print formatted table
hdr = f'{"Dataset":<18} {"Variant":<20} {"nDCG@5":>7} {"nDCG@10":>8} {"MRR@5":>7} {"R@5":>6} {"Lat":>7} {"Local%":>7}'
print(hdr)
print('-' * len(hdr))
for r in table:
    print(f'{r["dataset"]:<18} {r["variant"]:<20} {r["ndcg_at_5"]:.4f} {r["ndcg_at_10"]:.4f} {r["mrr_at_5"]:.4f} {r["recall_at_5"]:.4f} {r["avg_latency_ms"]:>6.1f}ms {r["local_hit_rate"]:>6.1%}')