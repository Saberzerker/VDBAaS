import json
import statistics

data = json.load(open(r'C:\Users\makar\new_vdb_testing\benchmark\results\full\parallel_hybrid\results.json'))
pq = data.get('per_query', [])

# Analyze locally-served queries
local_queries = [q for q in pq if q.get('served_locally')]
cloud_queries = [q for q in pq if not q.get('served_locally')]

print(f"=== LOCAL QUERIES ({len(local_queries)}) ===")
if local_queries:
    local_latencies = [q['latency_ms'] for q in local_queries]
    local_parallel_latencies = [q.get('parallel_search_latency_ms', 0) for q in local_queries]
    local_tier3_latencies = [q.get('tier3_latency_ms') or 0 for q in local_queries]
    local_t1 = [q.get('tier1_results', 0) for q in local_queries]
    local_t2 = [q.get('tier2_results', 0) for q in local_queries]
    local_admitted = [q.get('cache_admitted_count', 0) for q in local_queries]
    local_reranker_passed = [q.get('reranker_passed_count', 0) for q in local_queries]
    local_reranker_total = [q.get('reranker_total_count', 0) for q in local_queries]
    local_reranker_best = [q.get('reranker_best_relevance', -10) for q in local_queries]
    local_best_sim = [q.get('best_local_similarity', 0) for q in local_queries]
    
    print(f"Latency: min={min(local_latencies):.1f}, p50={statistics.median(local_latencies):.1f}, max={max(local_latencies):.1f}, avg={statistics.mean(local_latencies):.1f}")
    print(f"Parallel search latency: min={min(local_parallel_latencies):.1f}, avg={statistics.mean(local_parallel_latencies):.1f}, max={max(local_parallel_latencies):.1f}")
    print(f"Tier3 latency (cloud that was cancelled): avg={statistics.mean(local_tier3_latencies):.1f}")
    print(f"Tier1 results: min={min(local_t1)}, max={max(local_t1)}, avg={statistics.mean(local_t1):.1f}")
    print(f"Tier2 results: min={min(local_t2)}, max={max(local_t2)}, avg={statistics.mean(local_t2):.1f}")
    print(f"Cache admitted: min={min(local_admitted)}, max={max(local_admitted)}, avg={statistics.mean(local_admitted):.1f}")
    print(f"Reranker passed: min={min(local_reranker_passed)}, max={max(local_reranker_passed)}, avg={statistics.mean(local_reranker_passed):.1f}")
    print(f"Reranker total: min={min(local_reranker_total)}, max={max(local_reranker_total)}, avg={statistics.mean(local_reranker_total):.1f}")
    print(f"Reranker best: min={min(local_reranker_best):.2f}, avg={statistics.mean(local_reranker_best):.2f}, max={max(local_reranker_best):.2f}")
    print(f"Best local similarity: min={min(local_best_sim):.3f}, avg={statistics.mean(local_best_sim):.3f}, max={max(local_best_sim):.3f}")
    
    # Show first 10 local queries in detail
    print(f"\n--- First 10 local queries ---")
    for q in local_queries[:10]:
        print(f"  Q{q['query_num']}: lat={q['latency_ms']:.1f}ms, parallel={q.get('parallel_search_latency_ms',0):.1f}ms, "
              f"t1={q.get('tier1_results',0)}, t2={q.get('tier2_results',0)}, "
              f"admitted={q.get('cache_admitted_count',0)}, "
              f"reranker_best={q.get('reranker_best_relevance',-10):.2f}, "
              f"reranker_passed={q.get('reranker_passed_count',0)}/{q.get('reranker_total_count',0)}, "
              f"sim={q.get('best_local_similarity',0):.3f}")

print(f"\n=== CLOUD QUERIES ({len(cloud_queries)}) ===")
if cloud_queries:
    cloud_latencies = [q['latency_ms'] for q in cloud_queries]
    cloud_admitted = [q.get('cache_admitted_count', 0) for q in cloud_queries]
    print(f"Latency: min={min(cloud_latencies):.1f}, p50={statistics.median(cloud_latencies):.1f}, max={max(cloud_latencies):.1f}, avg={statistics.mean(cloud_latencies):.1f}")
    print(f"Cache admitted: avg={statistics.mean(cloud_admitted):.1f}")
    
    # Show reranker stats for cloud queries that had local results
    cloud_with_local = [q for q in cloud_queries if q.get('tier2_results', 0) + q.get('tier1_results', 0) > 0]
    print(f"Cloud queries with local results: {len(cloud_with_local)}")
    if cloud_with_local:
        reranker_best = [q.get('reranker_best_relevance', -10) for q in cloud_with_local]
        reranker_passed = [q.get('reranker_passed_count', 0) for q in cloud_with_local]
        reranker_total = [q.get('reranker_total_count', 0) for q in cloud_with_local]
        print(f"Reranker best relevance: min={min(reranker_best):.2f}, avg={statistics.mean(reranker_best):.2f}, max={max(reranker_best):.2f}")
        print(f"Reranker passed: total={sum(reranker_passed)}, avg={statistics.mean(reranker_passed):.2f}")
        print(f"Reranker total: total={sum(reranker_total)}, avg={statistics.mean(reranker_total):.2f}")
        
        # Distribution of reranker best relevance
        bins = {}
        for r in reranker_best:
            b = int(r)
            bins[b] = bins.get(b, 0) + 1
        print(f"\nReranker best relevance distribution:")
        for b in sorted(bins.keys()):
            print(f"  [{b}, {b+1}): {bins[b]} queries")