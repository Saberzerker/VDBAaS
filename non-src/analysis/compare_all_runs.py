"""Compare all four benchmark runs."""
import json

runs = {
    "Consensus": "benchmark/results/consensus_gate090/multipass_results.json",
    "State-Driven": "benchmark/results/state_driven_full_hybrid_gate090/multipass_results.json",
    "Bugfix-Seq": "benchmark/results/bugfix_sequential_gate090/multipass_results.json",
    "Decoupled": "benchmark/results/decoupled_phases_gate090/multipass_results.json",
}

cloud = 0.6738
reactive = 0.5450

print("=" * 80)
print("BENCHMARK COMPARISON: ALL FOUR RUNS")
print("=" * 80)

for name, path in runs.items():
    try:
        with open(path) as f:
            data = json.load(f)
        p3 = data["passes"][2]
        p1 = data["passes"][0]
        print(f"\n--- {name} ---")
        print(f"  P1 nDCG@5: {p1['nDCG@5']:.4f}  P3 nDCG@5: {p3['nDCG@5']:.4f}")
        print(f"  P3 MRR@5:  {p3['MRR@5']:.4f}  P3 Recall@5: {p3['Recall@5']:.4f}")
        print(f"  P3 Local%: {p3['local_hit_pct']:.1f}%  P3 Latency: {p3['avg_latency_ms']:.1f}ms")
        print(f"  P3 Anchors: {p3['anchors_total']} total, {p3['anchors_strong']} strong, {p3['anchors_medium']} medium, {p3['anchors_weak']} weak")
        print(f"  Cloud gap:  {cloud - p3['nDCG@5']:.4f} ({(cloud - p3['nDCG@5'])/cloud*100:.2f}%)")
        print(f"  Over reactive: {p3['nDCG@5'] - reactive:.4f} ({(p3['nDCG@5'] - reactive)/reactive*100:.1f}%)")
    except FileNotFoundError:
        print(f"\n--- {name} --- FILE NOT FOUND")

print("\n" + "=" * 80)
print("SUMMARY: P3 nDCG@5 ACROSS RUNS")
print("=" * 80)
for name, path in runs.items():
    try:
        with open(path) as f:
            data = json.load(f)
        p3 = data["passes"][2]
        print(f"  {name:20s}: {p3['nDCG@5']:.4f}  (cloud gap: {(cloud - p3['nDCG@5'])/cloud*100:.2f}%)")
    except FileNotFoundError:
        print(f"  {name:20s}: N/A")