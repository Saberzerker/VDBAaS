import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\benchmark\results\full\parallel_hybrid\results.json'))
pq = data.get('per_query', [])

# Count how many queries have >= 5 local results (tier1 + tier2)
enough_local = 0
total_tier1 = 0
total_tier2 = 0
local_has_k_but_no_rerank = 0

for q in pq:
    t1 = q.get('tier1_results', 0)
    t2 = q.get('tier2_results', 0)
    total = t1 + t2
    total_tier1 += t1
    total_tier2 += t2
    if total >= 5:
        enough_local += 1
    # Check: has >=5 local results but reranker_total_count = 0
    if total >= 5 and q.get('reranker_total_count', 0) == 0:
        local_has_k_but_no_rerank += 1

print(f"Total queries: {len(pq)}")
print(f"Avg tier1_results per query: {total_tier1/len(pq):.1f}")
print(f"Avg tier2_results per query: {total_tier2/len(pq):.1f}")
print(f"Queries with >= 5 local results: {enough_local} ({enough_local/len(pq)*100:.1f}%)")
print(f"Queries with >=5 local BUT reranker_total=0: {local_has_k_but_no_rerank}")

# Distribution of total local results
from collections import Counter
total_local = [q.get('tier1_results', 0) + q.get('tier2_results', 0) for q in pq]
dist = Counter(total_local)
print(f"\nDistribution of total local results (tier1+tier2):")
for k in sorted(dist.keys())[:20]:
    print(f"  {k} results: {dist[k]} queries")

# Check: what's the reranker threshold?
print(f"\nReranker threshold samples:")
for i in [0, 1, 50, 100, 500, 999]:
    if i < len(pq):
        q = pq[i]
        print(f"  Q{q['query_num']}: reranker_best={q.get('reranker_best_relevance', 'N/A')}, "
              f"reranker_passed={q.get('reranker_passed_count', 'N/A')}, "
              f"reranker_total={q.get('reranker_total_count', 'N/A')}, "
              f"local_sim={q.get('best_local_similarity', 'N/A'):.3f}, "
              f"t1={q.get('tier1_results', 0)}, t2={q.get('tier2_results', 0)}")