import json

# Compare P3 details between consensus and decoupled
runs = {
    "Consensus": "benchmark/results/consensus_fixes/consensus_fixes_mp3/multipass_results.json",
    "Decoupled": "benchmark/results/decoupled_phases_gate090/multipass_results.json",
}

for name, path in runs.items():
    with open(path) as f:
        data = json.load(f)
    p3 = data['passes'][2]
    print(f"\n=== {name} P3 ===")
    for k, v in sorted(p3.items()):
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        else:
            print(f"  {k}: {v}")