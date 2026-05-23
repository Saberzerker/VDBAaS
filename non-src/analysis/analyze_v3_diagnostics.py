#!/usr/bin/env python3
"""Analyze V3 QReCC anchor diagnostics."""
import json
import sys

diagnostics_path = "benchmark/results/v3/anchor_diagnostics.jsonl"
results_path = "benchmark/results/v3/qrecc_full_hybrid/results.json"
v2_path = "benchmark/results/v2/qrecc_full_hybrid/results.json"

# Load diagnostics
rows = []
with open(diagnostics_path) as f:
    for line in f:
        rows.append(json.loads(line))

print(f"Diagnostics snapshots: {len(rows)}")
print(f"Queries covered: {rows[0]['query_num']} to {rows[-1]['query_num']}")

anchor_counts = [r['total_anchors'] for r in rows]
print(f"Anchor count: min={min(anchor_counts)}, max={max(anchor_counts)}, final={anchor_counts[-1]}")

final = rows[-1]
confs = [a['confidence'] for a in final['anchors']]
print(f"Final confidence range: {min(confs):.3f} to {max(confs):.3f}, mean={sum(confs)/len(confs):.3f}")

ns = [a['n'] for a in final['anchors']]
print(f"Absorption count range: {min(ns)} to {max(ns)}, total={sum(ns)}")

sparsity = [r['markov'].get('sparsity', 0) for r in rows]
print(f"Markov sparsity: {sparsity[0]:.3f} to {sparsity[-1]:.3f}")

transitions = [r['markov'].get('total_transitions', 0) for r in rows]
print(f"Markov transitions: {transitions[0]:.1f} to {transitions[-1]:.1f}")

# Show anchor details
print("\n=== Final Anchor State ===")
for a in sorted(final['anchors'], key=lambda x: -x['n']):
    print(f"  #{a['id']:3d} conf={a['confidence']:.3f} type={a['type']:6s} n={a['n']:4d} radius={a['radius']:.4f}")

# V2 vs V3 comparison
v3 = json.load(open(results_path))['summary']
v2 = json.load(open(v2_path))['summary']

print("\n=== V3 vs V2 Comparison ===")
metrics = [
    ("nDCG@5", "mean_ndcg_at_5"),
    ("nDCG@10", "mean_ndcg_at_10"),
    ("MRR@5", "mean_mrr_at_k"),
    ("Recall@5", "mean_recall_at_k"),
    ("Latency", "avg_latency"),
    ("Local%", "local_hit_rate"),
]
print(f"{'Metric':<12} {'V2':>10} {'V3':>10} {'Delta':>10}")
print("-" * 45)
for name, key in metrics:
    v2v = v2.get(key, 0)
    v3v = v3.get(key, 0)
    d = v3v - v2v
    print(f"{name:<12} {v2v:>10.4f} {v3v:>10.4f} {d:>+10.4f}")

# Key V3 stats
print(f"\nPrediction accuracy: {v3.get('prediction_accuracy_pct', 0):.1f}%")
print(f"Prediction yield: {v3.get('prediction_yield_pct', 0):.1f}%")
print(f"T2 admissions: {v3.get('dynamic_admissions_total', 0)}")
print(f"T2 evictions: {v3.get('dynamic_evictions_total', 0)}")
print(f"Anchor count: {v3.get('anchor_system', {}).get('total_anchors', 0)}")
