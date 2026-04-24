import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\benchmark\results\full\parallel_hybrid\results.json'))
pq = data.get('per_query', [])

# Check queries where admissions stopped but skips are also zero
# These are queries where _cache_neighborhood_to_tier2 was never called
stopped = [q for q in pq[50:] if q.get('cache_admitted_count', 0) == 0 
           and q.get('cache_id_skip_count', 0) == 0 
           and q.get('cache_tier1_skip_count', 0) == 0]

print(f"Queries after Q50 with no cache activity: {len(stopped)}")

# Check: are these cloud-served queries?
cloud_stopped = [q for q in stopped if q.get('source') == 'tier3_cloud']
local_stopped = [q for q in stopped if q.get('source') != 'tier3_cloud']
print(f"  Cloud-served: {len(cloud_stopped)}")
print(f"  Local-served: {len(local_stopped)}")

# Check: do these queries have cloud results that could be cached?
# Look at the first few
for q in stopped[:5]:
    print(f"\n  Q{q['query_num']}: source={q['source']}, served_locally={q.get('served_locally')}, "
          f"admitted={q.get('cache_admitted_count',0)}, "
          f"id_skip={q.get('cache_id_skip_count',0)}, "
          f"t1_skip={q.get('cache_tier1_skip_count',0)}, "
          f"dyn_before={q.get('dynamic_size_before',0)}, "
          f"dyn_after={q.get('dynamic_size_after',0)}")

# Check: how many queries have ANY cache activity (admitted OR skipped)?
active = [q for q in pq if q.get('cache_admitted_count', 0) > 0 
          or q.get('cache_id_skip_count', 0) > 0 
          or q.get('cache_tier1_skip_count', 0) > 0]
print(f"\nQueries with ANY cache activity: {len(active)} / {len(pq)}")

# Check: what's the admission rate over time?
# Bucket by 50-query windows
for start in range(0, 1000, 100):
    end = start + 100
    bucket = pq[start:end]
    total_admitted = sum(q.get('cache_admitted_count', 0) for q in bucket)
    total_id_skip = sum(q.get('cache_id_skip_count', 0) for q in bucket)
    avg_dyn = sum(q.get('dynamic_size_after', 0) for q in bucket) / len(bucket)
    print(f"  Q{start+1:4d}-Q{end:4d}: admitted={total_admitted:4d}, id_skip={total_id_skip:3d}, avg_dyn_size={avg_dyn:.0f}")