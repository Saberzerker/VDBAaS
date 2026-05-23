"""Find and compare consensus results."""
import json, os

consensus_dir = 'benchmark/results/consensus_fixes'
for d in sorted(os.listdir(consensus_dir)):
    fp = os.path.join(consensus_dir, d, 'multipass_results.json')
    if os.path.exists(fp):
        with open(fp) as f:
            data = json.load(f)
        p3 = data['passes'][2]
        p1 = data['passes'][0]
        variant = data['config'].get('variant', 'unknown')
        gate = data['config'].get('gate_threshold', 'unknown')
        print(f"{d}")
        print(f"  variant={variant} gate={gate}")
        print(f"  P1 nDCG@5={p1['nDCG@5']:.4f}  P3 nDCG@5={p3['nDCG@5']:.4f}")
        print(f"  P3 Local={p3['local_hit_pct']}%  P3 Latency={p3['avg_latency_ms']}ms")
        print()

# Also check the qrecc final results
for d in ['qrecc_full_hybrid_final', 'qrecc_parallel_hybrid_final', 'qrecc_reactive_cache_final']:
    fp = os.path.join('benchmark/results', d, 'multipass_results.json')
    if os.path.exists(fp):
        with open(fp) as f:
            data = json.load(f)
        p3 = data['passes'][2]
        p1 = data['passes'][0]
        variant = data['config'].get('variant', 'unknown')
        gate = data['config'].get('gate_threshold', 'unknown')
        print(f"{d}")
        print(f"  variant={variant} gate={gate}")
        print(f"  P1 nDCG@5={p1['nDCG@5']:.4f}  P3 nDCG@5={p3['nDCG@5']:.4f}")
        print(f"  P3 Local={p3['local_hit_pct']}%  P3 Latency={p3['avg_latency_ms']}ms")
        print()