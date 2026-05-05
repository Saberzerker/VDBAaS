import json

data = json.load(open(r'C:\Users\makar\new_vdb_testing\benchmark\results\full\parallel_hybrid\results.json'))

# Check for nDCG in per-query results
pq = data.get('per_query', [])
if pq:
    q = pq[0]
    print("Per-query keys:", sorted(q.keys()))

# Check for aggregate metrics
for key in ['performance', 'metrics', 'evaluation', 'ndcg']:
    if key in data:
        print(f"\n{key}:")
        print(json.dumps(data[key], indent=2))