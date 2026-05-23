import json, os, numpy as np

base = r'C:\Users\makar\new_vdb_testing\benchmark\results'

# Check all gate086 dirs for real data
gate_dirs = [
    'nfcorpus_full_hybrid_gate086_post',
    'nfcorpus_parallel_hybrid_gate086_post',
    'nfcorpus_reactive_cache_gate086_post',
    'qrecc_reactive_gate086_multipass_smoke',
    'qrecc_reactive_gate086_smoke',
    'scifact_full_hybrid_gate086_post',
    'scifact_parallel_hybrid_gate086_post',
    'scifact_reactive_cache_gate086_post',
    'treccovid_full_hybrid_gate086_post',
    'treccovid_parallel_hybrid_gate086_post',
    'treccovid_reactive_cache_gate086_post',
    r'validation\qrecc_cloud_only_gate086',
]

print("GATE=0.86 RESULTS CHECK")
print("=" * 100)

for dirname in gate_dirs:
    rpath = os.path.join(base, dirname, 'results.json')
    if not os.path.exists(rpath):
        print(f"  {dirname:55s} | NO FILE")
        continue
    with open(rpath) as f:
        d = json.load(f)
    s = d.get('summary', {})
    pq = d.get('per_query', [])
    
    ndcg5 = s.get('mean_ndcg_at_5', s.get('mean_ndcg_at_k', None))
    lat = s.get('avg_latency', None)
    local = s.get('local_hit_rate', None)
    
    if pq:
        lat_pq = np.mean([q.get('latency_ms', 0) or 0 for q in pq])
        local_pq = sum(1 for q in pq if q.get('served_locally')) / len(pq)
    else:
        lat_pq = 0
        local_pq = 0
    
    ndcg_s = f'{ndcg5:.4f}' if ndcg5 is not None else 'N/A'
    lat_s = f'{lat:.1f}ms' if lat is not None else f'{lat_pq:.1f}ms'
    local_s = f'{local:.1f}%' if local is not None else f'{local_pq:.1%}'
    
    print(f"  {dirname:55s} | nDCG@5={ndcg_s:>8s} | lat={lat_s:>10s} | local={local_s:>8s} | queries={len(pq)}")