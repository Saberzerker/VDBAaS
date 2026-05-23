"""Full comparison including consensus baseline."""
import json, sys

cloud = 0.6738
reactive = 0.5450

runs = {
    "Consensus (baseline)": "benchmark/results/consensus_fixes/consensus_fixes_mp3/multipass_results.json",
    "State-Driven (broken)": "benchmark/results/state_driven_full_hybrid_gate090/multipass_results.json",
    "Bugfix-Seq (par->seq)": "benchmark/results/bugfix_sequential_gate090/multipass_results.json",
    "Decoupled (anchor_cnt)": "benchmark/results/decoupled_phases_gate090/multipass_results.json",
}

lines = []
lines.append("=" * 90)
lines.append("FULL BENCHMARK COMPARISON")
lines.append("=" * 90)
lines.append(f"{'Run':<30} {'P1 nDCG':>8} {'P3 nDCG':>8} {'Cloud%':>8} {'Local%':>8} {'Lat':>6} {'S/M/W':>10}")
lines.append("-" * 90)

for name, path in runs.items():
    try:
        with open(path) as f:
            data = json.load(f)
        p1 = data['passes'][0]
        p3 = data['passes'][2]
        cloud_gap = (cloud - p3['nDCG@5']) / cloud * 100
        anchors = f"{p3['anchors_strong']}/{p3['anchors_medium']}/{p3['anchors_weak']}"
        lines.append(f"{name:<30} {p1['nDCG@5']:>8.4f} {p3['nDCG@5']:>8.4f} {cloud_gap:>7.2f}% {p3['local_hit_pct']:>7.1f}% {p3['avg_latency_ms']:>5.1f}ms {anchors:>10}")
    except FileNotFoundError:
        lines.append(f"{name:<30} FILE NOT FOUND")

lines.append("")
lines.append(f"Cloud-only baseline: {cloud}")
lines.append(f"Reactive cache baseline: {reactive}")
lines.append("")
lines.append("Key deltas vs Consensus:")
consensus_p3 = 0.6576
for name, path in runs.items():
    try:
        with open(path) as f:
            data = json.load(f)
        p3 = data['passes'][2]['nDCG@5']
        delta = p3 - consensus_p3
        lines.append(f"  {name:<30} {delta:+.4f} ({delta/consensus_p3*100:+.2f}%)")
    except:
        pass

output = "\n".join(lines)
sys.stdout.buffer.write(output.encode("utf-8"))