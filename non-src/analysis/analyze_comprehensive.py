import json, os, numpy as np

base = r'C:\Users\makar\new_vdb_testing\benchmark\results'

def load_result(dirname):
    rpath = os.path.join(base, dirname, 'results.json')
    if not os.path.exists(rpath):
        return None
    with open(rpath) as f:
        d = json.load(f)
    s = d.get('summary', {})
    pq = d.get('per_query', [])
    if not pq or not s:
        return None
    ndcg5 = s.get('mean_ndcg_at_5', s.get('mean_ndcg_at_k', None))
    ndcg1 = s.get('mean_ndcg_at_1', None)
    mrr5 = s.get('mean_mrr_at_k', None)
    recall5 = s.get('mean_recall_at_k', None)
    lat = np.mean([q.get('latency_ms', 0) or 0 for q in pq])
    local = sum(1 for q in pq if q.get('served_locally')) / len(pq)
    t2_end = pq[-1].get('dynamic_size_after', 0)
    t2_cap = pq[-1].get('dynamic_capacity', 0)
    return {
        'ndcg5': ndcg5, 'ndcg1': ndcg1, 'mrr5': mrr5, 'recall5': recall5,
        'latency': lat, 'local': local, 't2_end': t2_end, 't2_cap': t2_cap,
        'queries': len(pq)
    }

def fmt(v, pct=False, ms=False):
    if v is None:
        return 'N/A'
    if pct:
        return f'{v:.1%}'
    if ms:
        return f'{v:.1f}ms'
    return f'{v:.4f}'

# ============================================================
# QReCC: Cold-start (gate=0.9) vs Pre-seeded (gate=0.86) vs V2
# ============================================================
print("=" * 130)
print("QReCC COMPREHENSIVE COMPARISON")
print("=" * 130)

datasets = {
    'Cold-start (gate=0.9)': {
        'cloud_only': 'validation/qrecc_cloud_only_quick',
        'true_lru': 'validation/qrecc_true_lru_quick',
        'reactive_cache': 'validation/qrecc_reactive_cache_quick',
        'full_hybrid': 'validation/qrecc_full_hybrid_quick',
        'parallel_hybrid': 'validation/qrecc_parallel_hybrid_quick',
    },
    'Pre-seeded (gate=0.86, May13)': {
        'true_lru': 'validation/qrecc_true_lru',
        'reactive_cache': 'validation/qrecc_reactive_cache',
        'full_hybrid': 'validation/qrecc_full_hybrid',
    },
    'V2 (gate=0.86, pre-seeded)': {
        'cloud_only': 'v2/qrecc_cloud_only',
        'reactive_cache': 'v2/qrecc_reactive_cache',
        'full_hybrid': 'v2/qrecc_full_hybrid',
        'parallel_hybrid': 'v2/qrecc_parallel_hybrid',
    },
}

for phase, variants in datasets.items():
    print(f"\n--- {phase} ---")
    print(f"{'Variant':20s} | {'nDCG@5':>8s} | {'nDCG@1':>8s} | {'MRR@5':>8s} | {'Recall@5':>8s} | {'Latency':>10s} | {'Local%':>7s} | {'T2 Fill':>10s} | {'Queries':>7s}")
    print("-" * 110)
    for label, dirname in variants.items():
        r = load_result(dirname)
        if r is None:
            print(f"{label:20s} | NO DATA")
            continue
        t2 = f"{r['t2_end']}/{r['t2_cap']}" if r['t2_cap'] else "N/A"
        print(f"{label:20s} | {fmt(r['ndcg5']):>8s} | {fmt(r['ndcg1']):>8s} | {fmt(r['mrr5']):>8s} | {fmt(r['recall5']):>8s} | {fmt(r['latency'], ms=True):>10s} | {fmt(r['local'], pct=True):>7s} | {t2:>10s} | {r['queries']:>7d}")

# ============================================================
# Gate sweep: NFCorpus, SciFact, TREC-COVID
# ============================================================
print("\n\n" + "=" * 130)
print("GATE THRESHOLD SWEEP (cold-start, post-seeding)")
print("=" * 130)

for dataset in ['nfcorpus', 'scifact', 'treccovid']:
    print(f"\n--- {dataset.upper()} ---")
    cloud_dir = f'validation/{dataset}_cloud_only' if dataset != 'treccovid' else f'{dataset}_cloud_only'
    # Try to find cloud_only
    cloud_r = load_result(cloud_dir)
    if cloud_r:
        print(f"  cloud_only baseline: nDCG@5={fmt(cloud_r['ndcg5'])}, lat={fmt(cloud_r['latency'], ms=True)}")
    
    # Also check beir_ prefix
    if cloud_r is None:
        cloud_dir2 = f'beir_{dataset}_cloud_only'
        cloud_r = load_result(cloud_dir2)
        if cloud_r:
            print(f"  cloud_only baseline: nDCG@5={fmt(cloud_r['ndcg5'])}, lat={fmt(cloud_r['latency'], ms=True)}")
    
    print(f"  {'Variant':35s} | {'nDCG@5':>8s} | {'Latency':>10s} | {'Local%':>7s}")
    print("  " + "-" * 75)
    
    for gate in ['084', '086', '088', '090', '092']:
        for variant in ['reactive_cache', 'full_hybrid', 'parallel_hybrid']:
            dirname = f'{dataset}_{variant}_gate{gate}_post'
            r = load_result(dirname)
            if r:
                print(f"  {variant + '_gate' + gate:35s} | {fmt(r['ndcg5']):>8s} | {fmt(r['latency'], ms=True):>10s} | {fmt(r['local'], pct=True):>7s}")

# QReCC gate sweep (smoke tests)
print(f"\n--- QRECC GATE SWEEP (smoke, 107 queries) ---")
for gate in ['084', '086', '088', '09', '092']:
    dirname = f'qrecc_reactive_gate{gate}_smoke'
    r = load_result(dirname)
    if r:
        print(f"  reactive_gate{gate:3s}: nDCG@5={fmt(r['ndcg5'])}, lat={fmt(r['latency'], ms=True)}, local={fmt(r['local'], pct=True)}")