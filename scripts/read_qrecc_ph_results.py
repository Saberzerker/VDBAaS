import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\benchmark\results\qrecc\full\parallel_hybrid\results.json'))
s = data.get('summary', {})
print('=== QReCC Parallel Hybrid ===')
print(f'Total queries: {s.get("total_queries", "N/A")}')
print(f'Avg latency: {s.get("avg_latency", 0):.1f}ms')
print(f'P50 latency: {s.get("p50_latency", 0):.1f}ms')
print(f'P95 latency: {s.get("p95_latency", 0):.1f}ms')
print()

# Hit rates
print('HIT RATES:')
print(f'  T1 (Permanent): {s.get("tier1_hit_rate", 0):.1f}%')
print(f'  T2 (Dynamic): {s.get("tier2_hit_rate", 0):.1f}%')
print(f'  T3 (Cloud): {s.get("tier3_hit_rate", 0):.1f}%')
print(f'  Local Total (T1+T2): {s.get("local_hit_rate", 0):.1f}%')
print()

if s.get('labeled_queries', 0):
    print('RETRIEVAL QUALITY:')
    print(f'  Labeled queries: {s.get("labeled_queries", 0)}')
    print(f'  Recall@5: {s.get("mean_recall_at_k", 0.0):.4f}')
    print(f'  MRR@5: {s.get("mean_mrr_at_k", 0.0):.4f}')
    print(f'  nDCG@5: {s.get("mean_ndcg_at_k", 0.0):.4f}')
    print(f'  Success@1: {s.get("mean_success_at_1", 0.0):.4f}')
print()

if s.get('session_count', 0):
    print('SESSION WORKLOAD:')
    print(f'  Sessions: {s.get("session_count", 0)}')
    print(f'  Mean turns/session: {s.get("mean_turns_per_session", 0.0):.2f}')
    print(f'  Turn-1 local hit: {s.get("turn1_local_hit_rate", 0.0)*100:.1f}%')
    print(f'  Later-turn local hit: {s.get("later_turn_local_hit_rate", 0.0)*100:.1f}%')
    print(f'  Mean session local: {s.get("mean_session_local_hit_rate", 0.0)*100:.1f}%')
    if s.get('mean_session_recall_at_k') is not None:
        print(f'  Mean session Recall@5: {s.get("mean_session_recall_at_k", 0.0):.4f}')
    if s.get('mean_session_mrr_at_k') is not None:
        print(f'  Mean session MRR@5: {s.get("mean_session_mrr_at_k", 0.0):.4f}')
    if s.get('mean_session_ndcg_at_k') is not None:
        print(f'  Mean session nDCG@5: {s.get("mean_session_ndcg_at_k", 0.0):.4f}')

# Anchor system
if s.get('anchor_system'):
    a = s['anchor_system']
    print('\nANCHOR SYSTEM:')
    print(f'  Total anchors: {a.get("total_anchors", 0)}')
    print(f'  Types: {a.get("anchor_types", {})}')
    print(f'  Avg strength: {a.get("avg_strength", 0):.4f}')
    print(f'  Avg radius: {a.get("avg_radius", 0):.4f}')
    print(f'  Prediction accuracy: {a.get("prediction_accuracy", 0):.1f}%')
    print(f'  Total hits: {a.get("total_hits", 0)}')
    print(f'  Total misses: {a.get("total_misses", 0)}')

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

# Cache stats
print('\nCACHE ADMISSION:')
print(f'  Admitted: {s.get("dynamic_admissions_total", 0)}')
print(f'  Evicted: {s.get("dynamic_evictions_total", 0)}')
print(f'  Duplicate skips: {s.get("dynamic_duplicate_skips_total", 0)}')