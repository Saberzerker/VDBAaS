import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\benchmark\results\full\parallel_hybrid\results.json'))
pq = data.get('per_query', [])

# Check first few queries
for i in range(min(5, len(pq))):
    q = pq[i]
    print(f"Q{q['query_num']}: src={q['source']}, local={q['served_locally']}, admitted={q['cache_admitted_count']}, dyn_before={q['dynamic_size_before']}, dyn_after={q['dynamic_size_after']}")

print("...")

# Check last few
for i in range(max(0, len(pq)-3), len(pq)):
    q = pq[i]
    print(f"Q{q['query_num']}: src={q['source']}, local={q['served_locally']}, admitted={q['cache_admitted_count']}, dyn_before={q['dynamic_size_before']}, dyn_after={q['dynamic_size_after']}")

# Count queries with non-zero admissions
admitted = sum(1 for q in pq if q.get('cache_admitted_count', 0) > 0)
print(f"\nQueries with admissions > 0: {admitted} / {len(pq)}")

# Count queries with tier2_results > 0
t2_hits = sum(1 for q in pq if q.get('tier2_results', 0) > 0)
print(f"Queries with tier2_results > 0: {t2_hits} / {len(pq)}")

# Check reranker
reranker_passed = sum(1 for q in pq if q.get('reranker_passed_count', 0) > 0)
print(f"Queries where reranker passed > 0: {reranker_passed} / {len(pq)}")

# Check reranker details
reranker_total = sum(q.get('reranker_total_count', 0) for q in pq)
reranker_passed_total = sum(q.get('reranker_passed_count', 0) for q in pq)
print(f"Reranker: {reranker_passed_total} passed / {reranker_total} total local results")