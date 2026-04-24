import json

with open(r'C:\Users\makar\new_vdb_testing\benchmark\results\full\parallel_hybrid\results.json', 'r') as f:
    data = json.load(f)

pq = data.get('per_query', [])
config = data.get('config', {})

print(f"=== BENCHMARK RESULTS (post-bug-fix) ===")
print(f"Total queries completed: {len(pq)} / {config.get('num_queries', '?')}")
print(f"Variant: {config.get('variant', '?')}")
print(f"Collection: {config.get('collection_name', '?')}")
print(f"Tier 1 size: {config.get('tier1_size', '?')}")
print(f"Tier 2 capacity: {config.get('tier2_capacity', '?')}")
print()

# Source distribution
sources = {}
total_cache_admitted = 0
total_cache_evicted = 0
total_cache_id_skip = 0
total_cache_tier1_skip = 0
total_cache_neighborhood_skip = 0
total_cache_insert_failed = 0
total_cache_duplicate_skip = 0
total_served_locally = 0
total_served_cloud = 0
total_tier2_results = 0
total_tier1_results = 0
prediction_hits = 0
final_dyn_size = 0

for q in pq:
    src = q.get('source', 'unknown')
    sources[src] = sources.get(src, 0) + 1
    total_cache_admitted += q.get('cache_admitted_count', 0)
    total_cache_evicted += q.get('cache_evicted_count', 0)
    total_cache_id_skip += q.get('cache_id_skip_count', 0)
    total_cache_tier1_skip += q.get('cache_tier1_skip_count', 0)
    total_cache_neighborhood_skip += q.get('cache_neighborhood_skip_count', 0)
    total_cache_insert_failed += q.get('cache_insert_failed_count', 0)
    total_cache_duplicate_skip += q.get('cache_duplicate_skip_count', 0)
    if q.get('served_locally'):
        total_served_locally += 1
    else:
        total_served_cloud += 1
    total_tier2_results += q.get('tier2_results', 0)
    total_tier1_results += q.get('tier1_results', 0)
    if q.get('prediction_hit'):
        prediction_hits += 1

if pq:
    final_dyn_size = pq[-1].get('dynamic_size_after', 0)

print("--- SOURCE DISTRIBUTION ---")
for k, v in sorted(sources.items()):
    print(f"  {k}: {v} ({v/len(pq)*100:.1f}%)")

print()
print("--- LOCAL vs CLOUD ---")
print(f"  Served locally: {total_served_locally} ({total_served_locally/len(pq)*100:.1f}%)")
print(f"  Served cloud: {total_served_cloud} ({total_served_cloud/len(pq)*100:.1f}%)")

print()
print("--- TIER 2 CACHE ---")
print(f"  Total admissions: {total_cache_admitted}")
print(f"  Total evictions: {total_cache_evicted}")
print(f"  ID skips (already in T2): {total_cache_id_skip}")
print(f"  Tier 1 skips (already local): {total_cache_tier1_skip}")
print(f"  Neighborhood skips (near-dup): {total_cache_neighborhood_skip}")
print(f"  Duplicate skips: {total_cache_duplicate_skip}")
print(f"  Insert failures: {total_cache_insert_failed}")
print(f"  Final Tier 2 size: {final_dyn_size}")
print(f"  Tier 2 capacity: {config.get('tier2_capacity', '?')}")
print(f"  Tier 2 fill rate: {final_dyn_size/config.get('tier2_capacity', 1)*100:.1f}%")

print()
print("--- PREDICTION ---")
print(f"  Prediction hits: {prediction_hits} ({prediction_hits/len(pq)*100:.1f}%)")

# Compute average latencies
local_latencies = [q['latency_ms'] for q in pq if q.get('served_locally')]
cloud_latencies = [q['latency_ms'] for q in pq if not q.get('served_locally')]
all_latencies = [q['latency_ms'] for q in pq]

if local_latencies:
    avg_local = sum(local_latencies) / len(local_latencies)
    print(f"\n--- LATENCY ---")
    print(f"  Avg local: {avg_local:.1f}ms (n={len(local_latencies)})")
if cloud_latencies:
    avg_cloud = sum(cloud_latencies) / len(cloud_latencies)
    print(f"  Avg cloud: {avg_cloud:.1f}ms (n={len(cloud_latencies)})")
if all_latencies:
    avg_all = sum(all_latencies) / len(all_latencies)
    print(f"  Avg overall: {avg_all:.1f}ms")

# Check if nDCG data exists
if 'performance' in data:
    print(f"\n--- PERFORMANCE ---")
    for k, v in data['performance'].items():
        print(f"  {k}: {v}")