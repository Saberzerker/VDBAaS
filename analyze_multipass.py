import json, os, numpy as np

base = r'C:\Users\makar\new_vdb_testing\benchmark\results\multipass'

variants = ['reactive_cache', 'full_hybrid', 'parallel_hybrid']
passes = [1, 2, 3]

# Also load cold-start baseline and cloud_only for reference
ref_base = r'C:\Users\makar\new_vdb_testing\benchmark\results\validation'

print("=" * 120)
print("QReCC MULTIPASS CONVERGENCE (cold-start P1 -> learned P2 -> converged P3)")
print("=" * 120)

# Cloud-only baseline
cloud_path = os.path.join(ref_base, 'qrecc_cloud_only_quick', 'results.json')
if os.path.exists(cloud_path):
    with open(cloud_path) as f:
        d = json.load(f)
    cloud_ndcg = d.get('summary', {}).get('mean_ndcg_at_5', None)
    cloud_lat = d.get('summary', {}).get('avg_latency', None)
    cloud_s = f"nDCG@5={cloud_ndcg:.4f}, lat={cloud_lat:.1f}ms" if cloud_ndcg else "N/A"
    print(f"  Cloud-only baseline: {cloud_s}")
    print()

header = f"{'Variant':20s} | {'P1 nDCG@5':>10s} | {'P2 nDCG@5':>10s} | {'P3 nDCG@5':>10s} | {'P1->P3 d':>10s} | {'P1 Local%':>10s} | {'P2 Local%':>10s} | {'P3 Local%':>10s} | {'P1 Lat':>8s} | {'P2 Lat':>8s} | {'P3 Lat':>8s} | {'P1 T2':>8s} | {'P2 T2':>8s} | {'P3 T2':>8s}"
print(header)
print("-" * len(header))

for variant in variants:
    ndcgs = []
    locals_list = []
    lats = []
    t2s = []
    
    for p in passes:
        dirname = f'qrecc_{variant}_p{p}_quick'
        rpath = os.path.join(base, dirname, 'results.json')
        if not os.path.exists(rpath):
            ndcgs.append(None)
            locals_list.append(None)
            lats.append(None)
            t2s.append(None)
            continue
        
        with open(rpath) as f:
            d = json.load(f)
        s = d.get('summary', {})
        pq = d.get('per_query', [])
        
        ndcg = s.get('mean_ndcg_at_5', s.get('mean_ndcg_at_k', None))
        lat = np.mean([q.get('latency_ms', 0) or 0 for q in pq]) if pq else 0
        local = sum(1 for q in pq if q.get('served_locally')) / len(pq) if pq else 0
        t2_end = pq[-1].get('dynamic_size_after', 0) if pq else 0
        t2_cap = pq[-1].get('dynamic_capacity', 0) if pq else 0
        
        ndcgs.append(ndcg)
        locals_list.append(local)
        lats.append(lat)
        t2s.append(f"{t2_end}/{t2_cap}" if t2_cap else "N/A")
    
    def fmt(v, pct=False, ms=False):
        if v is None: return "N/A"
        if pct: return f"{v:.1%}"
        if ms: return f"{v:.1f}ms"
        return f"{v:.4f}"
    
    delta = None
    if ndcgs[0] is not None and ndcgs[2] is not None:
        delta = ndcgs[2] - ndcgs[0]
    
    print(f"{variant:20s} | {fmt(ndcgs[0]):>10s} | {fmt(ndcgs[1]):>10s} | {fmt(ndcgs[2]):>10s} | {fmt(delta):>10s} | {fmt(locals_list[0], pct=True):>10s} | {fmt(locals_list[1], pct=True):>10s} | {fmt(locals_list[2], pct=True):>10s} | {fmt(lats[0], ms=True):>8s} | {fmt(lats[1], ms=True):>8s} | {fmt(lats[2], ms=True):>8s} | {t2s[0]:>8s} | {t2s[1]:>8s} | {t2s[2]:>8s}")

# Also compare with cold-start single-pass and pre-seeded
print()
print("=" * 120)
print("REFERENCE: Cold-start single-pass (gate=0.9) vs Pre-seeded (gate=0.86)")
print("=" * 120)
ref_dirs = {
    'Cold-start reactive': 'qrecc_reactive_cache_quick',
    'Cold-start full_hybrid': 'qrecc_full_hybrid_quick',
    'Cold-start parallel': 'qrecc_parallel_hybrid_quick',
    'Pre-seeded reactive': 'qrecc_reactive_cache',
    'Pre-seeded full_hybrid': 'qrecc_full_hybrid',
}
print(f"{'Condition':30s} | {'nDCG@5':>10s} | {'Local%':>10s} | {'Latency':>10s}")
print("-" * 70)
for label, dirname in ref_dirs.items():
    rpath = os.path.join(ref_base, dirname, 'results.json')
    if not os.path.exists(rpath):
        print(f"{label:30s} | NO FILE")
        continue
    with open(rpath) as f:
        d = json.load(f)
    s = d.get('summary', {})
    pq = d.get('per_query', [])
    ndcg = s.get('mean_ndcg_at_5', s.get('mean_ndcg_at_k', None))
    lat = np.mean([q.get('latency_ms', 0) or 0 for q in pq]) if pq else 0
    local = sum(1 for q in pq if q.get('served_locally')) / len(pq) if pq else 0
    print(f"{label:30s} | {fmt(ndcg):>10s} | {fmt(local, pct=True):>10s} | {fmt(lat, ms=True):>10s}")

# Per-pass detail for each variant
print()
print("=" * 120)
print("PER-PASS DETAIL")
print("=" * 120)
for variant in variants:
    print(f"\n--- {variant} ---")
    for p in passes:
        dirname = f'qrecc_{variant}_p{p}_quick'
        rpath = os.path.join(base, dirname, 'results.json')
        if not os.path.exists(rpath):
            print(f"  P{p}: NO FILE")
            continue
        with open(rpath) as f:
            d = json.load(f)
        s = d.get('summary', {})
        pq = d.get('per_query', [])
        
        ndcg5 = s.get('mean_ndcg_at_5', s.get('mean_ndcg_at_k', None))
        ndcg1 = s.get('mean_ndcg_at_1', None)
        mrr5 = s.get('mean_mrr_at_k', None)
        recall5 = s.get('mean_recall_at_k', None)
        lat = np.mean([q.get('latency_ms', 0) or 0 for q in pq]) if pq else 0
        local = sum(1 for q in pq if q.get('served_locally')) / len(pq) if pq else 0
        t2_end = pq[-1].get('dynamic_size_after', 0) if pq else 0
        t2_cap = pq[-1].get('dynamic_capacity', 0) if pq else 0
        pred_hits = sum(1 for q in pq if q.get('prediction_hit')) / len(pq) if pq else 0
        
        print(f"  P{p}: nDCG@5={fmt(ndcg5)}, nDCG@1={fmt(ndcg1)}, MRR@5={fmt(mrr5)}, Recall@5={fmt(recall5)}, lat={lat:.1f}ms, local={local:.1%}, T2={t2_end}/{t2_cap}, pred_hits={pred_hits:.1%}")