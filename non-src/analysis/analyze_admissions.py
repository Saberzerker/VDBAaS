import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\benchmark\results\full\parallel_hybrid\results.json'))
pq = data.get('per_query', [])

# Check admissions over time
print("=== ADMISSIONS OVER TIME ===")
print(f"{'Query':>6} {'Admitted':>8} {'ID_skip':>7} {'T1_skip':>7} {'Neigh_skip':>10} {'Dup_skip':>7} {'Insert_fail':>11} {'Dyn_before':>10} {'Dyn_after':>10}")

# First 20 queries
for q in pq[:20]:
    print(f"{q['query_num']:>6} {q.get('cache_admitted_count',0):>8} {q.get('cache_id_skip_count',0):>7} {q.get('cache_tier1_skip_count',0):>7} {q.get('cache_neighborhood_skip_count',0):>10} {q.get('cache_duplicate_skip_count',0):>7} {q.get('cache_insert_failed_count',0):>11} {q.get('dynamic_size_before',0):>10} {q.get('dynamic_size_after',0):>10}")

# Last 20 queries
print("\n... Last 20 queries ...")
for q in pq[-20:]:
    print(f"{q['query_num']:>6} {q.get('cache_admitted_count',0):>8} {q.get('cache_id_skip_count',0):>7} {q.get('cache_tier1_skip_count',0):>7} {q.get('cache_neighborhood_skip_count',0):>10} {q.get('cache_duplicate_skip_count',0):>7} {q.get('cache_insert_failed_count',0):>11} {q.get('dynamic_size_before',0):>10} {q.get('dynamic_size_after',0):>10}")

# Summary
total_admitted = sum(q.get('cache_admitted_count', 0) for q in pq)
total_id_skip = sum(q.get('cache_id_skip_count', 0) for q in pq)
total_t1_skip = sum(q.get('cache_tier1_skip_count', 0) for q in pq)
total_neigh_skip = sum(q.get('cache_neighborhood_skip_count', 0) for q in pq)
total_dup_skip = sum(q.get('cache_duplicate_skip_count', 0) for q in pq)
total_insert_fail = sum(q.get('cache_insert_failed_count', 0) for q in pq)

print(f"\n=== TOTALS ===")
print(f"Admitted: {total_admitted}")
print(f"ID skip (already in T2): {total_id_skip}")
print(f"T1 skip (already local): {total_t1_skip}")
print(f"Neighborhood skip: {total_neigh_skip}")
print(f"Dup skip: {total_dup_skip}")
print(f"Insert fail: {total_insert_fail}")

# Queries with zero admissions after first 50 (should be filling)
late_queries = [q for q in pq[50:] if q.get('cache_admitted_count', 0) == 0 and q.get('cache_id_skip_count', 0) == 0 and q.get('cache_tier1_skip_count', 0) == 0]
print(f"\nQueries after Q50 with zero admissions AND zero skips: {len(late_queries)}")
print(f"(These are queries where Tier 2 cache was not attempted at all)")