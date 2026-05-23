import json
for n in ['consensus_fixes_mp3','parallel_hybrid_mp3','reactive_cache_mp3']:
    d = json.load(open(f'benchmark/results/consensus_fixes/{n}/multipass_results.json'))
    for p in d['passes']:
        pid = p['pass']
        cs = p['cache_size']
        t2 = p['tier2_pct']
        t3 = p['tier3_pct']
        lh = p['local_hit_pct']
        ndcg = p['nDCG@5']
        print(f'{n} P{pid}: cache={cs} T2={t2}% T3={t3}% local={lh}% nDCG={ndcg:.4f}')
    print()