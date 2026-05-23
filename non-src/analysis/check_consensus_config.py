import json
with open('benchmark/results/consensus_fixes/consensus_fixes_mp3/multipass_results.json') as f:
    data = json.load(f)
print('Config:', json.dumps(data['config'], indent=2))
print()
for p in data['passes']:
    t1 = p.get('tier1_pct', '?')
    t2 = p.get('tier2_pct', '?')
    t3 = p.get('tier3_pct', '?')
    print(f"Pass {p['pass']}: nDCG@5={p['nDCG@5']:.4f} Local={p['local_hit_pct']}% T1={t1}% T2={t2}% T3={t3}% Lat={p['avg_latency_ms']}ms")