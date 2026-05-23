import json
from pathlib import Path

baselines_dir = Path(r'C:\Users\makar\new_vdb_testing\benchmark\results\baselines')
models = [
    'retriever_sentence-transformers_all-MiniLM-L6-v2',
    'retriever_sentence-transformers_all-mpnet-base-v2',
    'retriever_sentence-transformers_multi-qa-mpnet-base-dot-v1',
]
workloads = ['qrecc', 'beir_nfcorpus', 'beir_scifact']

print(f"{'Model':<55} {'Workload':<15} {'nDCG@5':>7} {'MRR@5':>7} {'R@5':>7} {'Lat':>7}")
print('-' * 100)

for model in models:
    for wl in workloads:
        rpath = baselines_dir / model / wl / 'results.json'
        if not rpath.exists():
            rpath = baselines_dir / model / wl.replace('_', '/') / 'results.json'
        if not rpath.exists():
            print(f"{model:<55} {wl:<15} MISSING")
            continue
        data = json.load(open(rpath))
        s = data.get('summary', {})
        ndcg5 = s.get('mean_ndcg_at_5', s.get('mean_ndcg_at_k', 0))
        mrr5 = s.get('mean_mrr_at_5', s.get('mean_mrr_at_k', 0))
        recall5 = s.get('mean_recall_at_5', s.get('mean_recall_at_k', 0))
        lat = s.get('avg_latency', 0) or s.get('avg_latency_ms', 0)
        print(f"{model:<55} {wl:<15} {ndcg5:.4f} {mrr5:.4f} {recall5:.4f} {lat:.1f}ms")
    print()