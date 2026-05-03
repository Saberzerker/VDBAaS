import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\benchmark\results\qrecc\full\parallel_hybrid\results.json'))
s = data.get('summary', {})

# Compare with cloud-only baseline
cloud = {
    'nDCG@5': 0.6738, 'MRR@5': 0.6426, 'Recall@5': 0.7842,
    'Success@1': 0.5379, 'Avg latency': 168.3, 'P50 latency': 167.6,
    'Session nDCG@5': 0.6927, 'Session MRR@5': 0.6645,
}

print('=== QReCC Parallel Hybrid v2 (Mega-Anchor Fix) ===')
print(f'Total queries: {s.get("total_queries", "N/A")}')
print(f'Avg latency: {s.get("avg_latency", 0):.1f}ms (cloud: {cloud["Avg latency"]:.1f}ms)')
print(f'P50 latency: {s.get("p50_latency", 0):.1f}ms (cloud: {cloud["P50 latency"]:.1f}ms)')
print()

print('HIT RATES:')
print(f'  T1 (Permanent): {s.get("tier1_hit_rate", 0):.1f}%')
print(f'  T2 (Dynamic): {s.get("tier2_hit_rate", 0):.1f}%')
print(f'  T3 (Cloud): {s.get("tier3_hit_rate", 0):.1f}%')
print(f'  Local Total (T1+T2): {s.get("local_hit_rate", 0):.1f}%')
print()

if s.get('labeled_queries', 0):
    print('RETRIEVAL QUALITY:')
    ndcg = s.get('mean_ndcg_at_k', 0.0)
    mrr = s.get('mean_mrr_at_k', 0.0)
    recall = s.get('mean_recall_at_k', 0.0)
    s1 = s.get('mean_success_at_1', 0.0)
    print(f'  nDCG@5: {ndcg:.4f} (cloud: {cloud["nDCG@5"]:.4f}, delta: {(ndcg-cloud["nDCG@5"])*100:+.1f}%)')
    print(f'  MRR@5: {mrr:.4f} (cloud: {cloud["MRR@5"]:.4f}, delta: {(mrr-cloud["MRR@5"])*100:+.1f}%)')
    print(f'  Recall@5: {recall:.4f} (cloud: {cloud["Recall@5"]:.4f})')
    print(f'  Success@1: {s1:.4f} (cloud: {cloud["Success@1"]:.4f})')
print()

if s.get('session_count', 0):
    print('SESSION WORKLOAD:')
    print(f'  Sessions: {s.get("session_count", 0)}')
    print(f'  Mean turns/session: {s.get("mean_turns_per_session", 0.0):.2f}')
    print(f'  Turn-1 local hit: {s.get("turn1_local_hit_rate", 0.0)*100:.1f}%')
    print(f'  Later-turn local hit: {s.get("later_turn_local_hit_rate", 0.0)*100:.1f}%')
    print(f'  Mean session local: {s.get("mean_session_local_hit_rate", 0.0)*100:.1f}%')
    sndcg = s.get('mean_session_ndcg_at_k', 0.0)
    smrr = s.get('mean_session_mrr_at_k', 0.0)
    print(f'  Session nDCG@5: {sndcg:.4f} (cloud: {cloud["Session nDCG@5"]:.4f})')
    print(f'  Session MRR@5: {smrr:.4f} (cloud: {cloud["Session MRR@5"]:.4f})')

# Anchor system
if s.get('anchor_system'):
    a = s['anchor_system']
    print('\nANCHOR SYSTEM:')
    print(f'  Total anchors: {a.get("total_anchors", 0)}')
    print(f'  Types: {a.get("anchor_types", {})}')
    print(f'  Avg strength: {a.get("avg_strength", 0):.2f}')
    print(f'  Avg radius: {a.get("avg_radius", 0):.4f}')
    print(f'  Epsilon: {a.get("epsilon", 0):.4f}')
    print(f'  Max radius: {a.get("max_radius", 0):.4f}')
    print(f'  Prediction accuracy: {a.get("prediction_accuracy", 0):.1f}%')
    print(f'  Total hits: {a.get("total_hits", 0)}')
    print(f'  Total misses: {a.get("total_misses", 0)}')
    mk = a.get('markov', {})
    print(f'  Markov transitions: {mk.get("total_transitions", 0)}')
    print(f'  Markov sparsity: {mk.get("sparsity", 0):.2f}')

# Prediction metrics
print('\nPREDICTION METRICS:')
print(f'  Accuracy: {s.get("prediction_accuracy_pct", 0):.1f}%')
print(f'  Tier 2 hit rate: {s.get("tier2_hit_rate_pct", 0):.1f}%')
print(f'  Prediction yield: {s.get("prediction_yield_pct", 0):.1f}%')

# Source distribution
sources = {}
for row in data.get('per_query', []):
    src = row.get('source', 'unknown')
    sources[src] = sources.get(src, 0) + 1
print('\nSOURCE DISTRIBUTION:')
for src, count in sorted(sources.items()):
    print(f'  {src}: {count} ({count/len(data.get("per_query", []))*100:.1f}%)')