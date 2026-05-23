import json
for name in ['consensus_fixes_mp3', 'parallel_hybrid_mp3', 'reactive_cache_mp3']:
    d = json.load(open(f'benchmark/results/consensus_fixes/{name}/multipass_results.json'))
    print(f'=== {name} ===')
    print(f'  config: {json.dumps(d["config"], indent=4)}')
    for p in d['passes']:
        pid = p['pass']
        cs = p['cache_size']
        cap = p.get('dynamic_capacity', '?')
        print(f'  P{pid}: cache_size={cs} capacity={cap}')
    print()