import json
from pathlib import Path
from statistics import mean

# ============================================================
# MASTER COMPARISON TABLE — CLEF 2026
# All methods × all datasets × multi-k metrics
# ============================================================

results_dir = Path(r'C:\Users\makar\new_vdb_testing\benchmark\results')
v2_dir = results_dir / 'v2'
baselines_dir = results_dir / 'baselines'

# ============================================================
# V2 System Results (post reactive admission fix)
# ============================================================
v2_data = []
datasets_v2 = ['qrecc', 'beir_nfcorpus', 'beir_scifact']
variants = ['cloud_only', 'local_full', 'full_hybrid', 'parallel_hybrid', 'reactive_cache']

for ds in datasets_v2:
    for var in variants:
        rpath = v2_dir / f'{ds}_{var}' / 'results.json'
        if not rpath.exists():
            continue
        data = json.load(open(rpath))
        s = data.get('summary', {})
        pq = data.get('per_query', [])
        lats = [q.get('latency_ms', 0) for q in pq if q.get('latency_ms')]
        avg_lat = mean(lats) if lats else 0
        local_sources = sum(1 for q in pq if q.get('source') in ('tier1_permanent', 'tier2_dynamic'))
        local_pct = local_sources / len(pq) if pq else 0
        
        v2_data.append({
            'category': 'system_v2',
            'dataset': ds,
            'method': var,
            'model': 'intfloat/e5-base-v2',
            'ndcg_at_1': round(s.get('mean_ndcg_at_1', 0) or 0, 4),
            'ndcg_at_3': round(s.get('mean_ndcg_at_3', 0) or 0, 4),
            'ndcg_at_5': round(s.get('mean_ndcg_at_5', 0) or s.get('mean_ndcg_at_k', 0) or 0, 4),
            'ndcg_at_10': round(s.get('mean_ndcg_at_10', 0) or 0, 4),
            'mrr_at_5': round(s.get('mean_mrr_at_5', 0) or s.get('mean_mrr_at_k', 0) or 0, 4),
            'recall_at_5': round(s.get('mean_recall_at_5', 0) or s.get('mean_recall_at_k', 0) or 0, 4),
            'avg_latency_ms': round(avg_lat, 1),
            'local_hit_rate': round(local_pct, 4),
            'n_queries': len(pq),
            'n_labeled': int(s.get('labeled_queries', 0)),
        })

# ============================================================
# Baseline Results (BM25, LRU, Freq, Random, External Retrievers)
# ============================================================
baseline_configs = [
    ('bm25', 'bm25', None),
    ('true_lru', 'true_lru', None),
    ('freq_cache', 'freq_cache', None),
    ('random_15pct', 'random_15pct', None),
    ('retriever_sentence-transformers_all-MiniLM-L6-v2', 'retriever_minilm', 'sentence-transformers/all-MiniLM-L6-v2'),
    ('retriever_sentence-transformers_all-mpnet-base-v2', 'retriever_mpnet', 'sentence-transformers/all-mpnet-base-v2'),
    ('retriever_sentence-transformers_multi-qa-mpnet-base-dot-v1', 'retriever_multiqa', 'sentence-transformers/multi-qa-mpnet-base-dot-v1'),
]

baseline_datasets = {
    'qrecc': 'qrecc',
    'beir_nfcorpus': 'beir/nfcorpus',
    'beir_scifact': 'beir/scifact',
}

for dir_name, method_name, model_name in baseline_configs:
    for ds_key, ds_path in baseline_datasets.items():
        rpath = baselines_dir / dir_name / ds_path / 'results.json'
        if not rpath.exists():
            continue
        data = json.load(open(rpath))
        s = data.get('summary', {})
        pq = data.get('per_query', [])
        lats = [q.get('latency_ms', 0) for q in pq if q.get('latency_ms')]
        avg_lat = mean(lats) if lats else 0
        
        v2_data.append({
            'category': 'baseline',
            'dataset': ds_key,
            'method': method_name,
            'model': model_name or 'bm25/none',
            'ndcg_at_1': round(s.get('mean_ndcg_at_1', 0) or 0, 4),
            'ndcg_at_3': round(s.get('mean_ndcg_at_3', 0) or 0, 4),
            'ndcg_at_5': round(s.get('mean_ndcg_at_5', 0) or s.get('mean_ndcg_at_k', 0) or 0, 4),
            'ndcg_at_10': round(s.get('mean_ndcg_at_10', 0) or 0, 4),
            'mrr_at_5': round(s.get('mean_mrr_at_5', 0) or s.get('mean_mrr_at_k', 0) or 0, 4),
            'recall_at_5': round(s.get('mean_recall_at_5', 0) or s.get('mean_recall_at_k', 0) or 0, 4),
            'avg_latency_ms': round(avg_lat, 1),
            'local_hit_rate': 0.0,
            'n_queries': len(pq),
            'n_labeled': int(s.get('labeled_queries', 0)),
        })

# Save
out = v2_dir / 'master_comparison_table.json'
with open(out, 'w') as f:
    json.dump(v2_data, f, indent=2)
print(f'Saved {len(v2_data)} rows to {out}')

# Print formatted table
print(f'\n{"Dataset":<18} {"Method":<25} {"Model":<20} {"nDCG@5":>7} {"nDCG@10":>8} {"MRR@5":>7} {"R@5":>6} {"Lat":>7} {"Local%":>7}')
print('-' * 105)
for r in sorted(v2_data, key=lambda x: (x['dataset'], x['category'], x['method'])):
    print(f'{r["dataset"]:<18} {r["method"]:<25} {r["model"]:<20} {r["ndcg_at_5"]:.4f} {r["ndcg_at_10"]:.4f} {r["mrr_at_5"]:.4f} {r["recall_at_5"]:.4f} {r["avg_latency_ms"]:>6.1f}ms {r["local_hit_rate"]:>6.1%}')