#!/usr/bin/env python3
"""Analyze QReCC cold-start results - fixed for None values."""
import json, os, numpy as np
from collections import Counter

base = r'C:\Users\makar\new_vdb_testing\benchmark\results\validation'

def safe_float(val, default=0.0):
    if val is None:
        return default
    return float(val)

variants_new = {
    'qrecc_cloud_only_quick': 'cloud_only',
    'qrecc_true_lru_quick': 'true_lru',
    'qrecc_reactive_cache_quick': 'reactive_cache',
    'qrecc_full_hybrid_quick': 'full_hybrid',
    'qrecc_parallel_hybrid_quick': 'parallel_hybrid',
}

print("=" * 100)
print("QReCC COLD-START RESULTS (release-04, gate=0.9)")
print("=" * 100)

for dirname, label in variants_new.items():
    rpath = os.path.join(base, dirname, 'results.json')
    if not os.path.exists(rpath):
        print(f"{label:20s} | NO FILE")
        continue
    with open(rpath) as f:
        d = json.load(f)
    pq = d.get('per_query', [])
    if not pq:
        print(f"{label:20s} | EMPTY per_query")
        continue

    latencies = [safe_float(q.get('latency_ms', 0)) for q in pq]
    sources = [q.get('source', 'unknown') for q in pq]
    local = sum(1 for q in pq if q.get('served_locally'))
    admitted = sum(safe_float(q.get('cache_admitted_count', 0)) for q in pq)
    evicted = sum(safe_float(q.get('cache_evicted_count', 0)) for q in pq)
    pred_hits = sum(1 for q in pq if q.get('prediction_hit'))
    t2_end = safe_float(pq[-1].get('dynamic_size_after', 0))
    t2_cap = safe_float(pq[-1].get('dynamic_capacity', 0))
    gate_signals = [safe_float(q.get('gate_signal', 0)) for q in pq]
    gate_thresholds = [safe_float(q.get('gate_threshold', 0.9)) for q in pq]
    best_cosines = [safe_float(q.get('best_local_similarity', 0)) for q in pq]
    gate_pass = sum(1 for gs, gt in zip(gate_signals, gate_thresholds) if gs >= gt)

    src_counts = Counter(sources)

    print(f"\n{label}:")
    print(f"  Queries: {len(pq)}")
    print(f"  Mean latency: {np.mean(latencies):.1f}ms (p50={np.percentile(latencies, 50):.1f}, p95={np.percentile(latencies, 95):.1f})")
    print(f"  Local serve rate: {local/len(pq):.1%} ({local}/{len(pq)})")
    print(f"  Gate pass rate: {gate_pass/len(pq):.1%} ({gate_pass}/{len(pq)})")
    print(f"  Mean gate_signal: {np.mean(gate_signals):.4f}")
    print(f"  Mean gate_threshold: {np.mean(gate_thresholds):.4f}")
    print(f"  Mean best_cosine: {np.mean(best_cosines):.4f}")
    print(f"  Source distribution: {dict(src_counts)}")
    if t2_cap > 0:
        print(f"  T2 end state: {int(t2_end)}/{int(t2_cap)} ({t2_end/t2_cap*100:.1f}% full)")
    print(f"  Cache admitted: {int(admitted)}, evicted: {int(evicted)}")
    print(f"  Prediction hits: {pred_hits}/{len(pq)} ({pred_hits/len(pq)*100:.1f}%)")

# Also check old pre-seeded results
print("\n" + "=" * 100)
print("QReCC PRE-SEEDED RESULTS (release-03, gate=0.86, May 13th)")
print("=" * 100)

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
    pq = d.get('per_query', [])
    if not pq:
        print(f"{label:20s} | EMPTY per_query")
        continue

    latencies = [safe_float(q.get('latency_ms', 0)) for q in pq]
    sources = [q.get('source', 'unknown') for q in pq]
    local = sum(1 for q in pq if q.get('served_locally'))
    t2_end = safe_float(pq[-1].get('dynamic_size_after', 0))
    t2_cap = safe_float(pq[-1].get('dynamic_capacity', 0))
    gate_signals = [safe_float(q.get('gate_signal', 0)) for q in pq]
    best_cosines = [safe_float(q.get('best_local_similarity', 0)) for q in pq]

    src_counts = Counter(sources)

    print(f"\n{label}:")
    print(f"  Queries: {len(pq)}")
    print(f"  Mean latency: {np.mean(latencies):.1f}ms")
    print(f"  Local serve rate: {local/len(pq):.1%}")
    print(f"  Mean gate_signal: {np.mean(gate_signals):.4f}")
    print(f"  Mean best_cosine: {np.mean(best_cosines):.4f}")
    print(f"  Source distribution: {dict(src_counts)}")
    if t2_cap > 0:
        print(f"  T2 end state: {int(t2_end)}/{int(t2_cap)} ({t2_end/t2_cap*100:.1f}% full)")

# Check v2 results (the good ones with nDCG)
print("\n" + "=" * 100)
print("QReCC V2 RESULTS (with nDCG, May 13th)")
print("=" * 100)

v2_path = r'C:\Users\makar\new_vdb_testing\benchmark\results\v2'
v2_variants = ['qrecc_cloud_only', 'qrecc_true_lru', 'qrecc_reactive_cache', 'qrecc_full_hybrid', 'qrecc_parallel_hybrid']

for dirname in v2_variants:
    rpath = os.path.join(v2_path, dirname, 'results.json')
    if not os.path.exists(rpath):
        print(f"{dirname:25s} | NO FILE")
        continue
    with open(rpath) as f:
        d = json.load(f)
    summary = d.get('summary', {})
    ndcg = summary.get('mean_ndcg_at_5', 'N/A')
    lat = summary.get('avg_latency', summary.get('mean_latency_ms', 'N/A'))
    local = summary.get('local_hit_rate', 'N/A')
    t2_pct = summary.get('tier2_hit_rate_pct', 'N/A')
    if isinstance(ndcg, float):
        ndcg = f"{ndcg:.4f}"
    if isinstance(lat, float):
        lat = f"{lat:.1f}ms"
    if isinstance(local, float):
        local = f"{local:.1f}%"
    print(f"{dirname:25s} | nDCG@5={ndcg} | lat={lat} | local_hit={local} | T2_hit={t2_pct}")

# Check convergence results (multi-pass)
print("\n" + "=" * 100)
print("QReCC CONVERGENCE RESULTS (multi-pass, May 13th)")
print("=" * 100)

conv_dirs = ['convergence_20260427_233921', 'convergence_20260427_234951', 'convergence_20260428_001053', 'convergence_final']
conv_base = r'C:\Users\makar\new_vdb_testing\benchmark\results'

for cdir in conv_dirs:
    cpath = os.path.join(conv_base, cdir, 'convergence_summary.json')
    if os.path.exists(cpath):
        with open(cpath) as f:
            cs = json.load(f)
        print(f"\n{cdir}:")
        if isinstance(cs, dict):
            for k, v in cs.items():
                if isinstance(v, (int, float, str)):
                    print(f"  {k}: {v}")