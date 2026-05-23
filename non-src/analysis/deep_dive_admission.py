"""
Deep dive part 2: Compare admission logs and reuse patterns.
"""
import json

# Load admission logs for both runs
for run_name, run_dir in [
    ("Consensus", "benchmark/results/consensus_fixes/consensus_fixes_mp3"),
    ("Decoupled", "benchmark/results/decoupled_phases_gate090"),
]:
    print(f"\n{'='*80}")
    print(f"ADMISSION LOG ANALYSIS: {run_name}")
    print(f"{'='*80}")

    for p in [1, 2, 3]:
        try:
            with open(f"{run_dir}/pass{p}_admission_log.json") as f:
                log = json.load(f)

            reactive = sum(1 for e in log if e.get('admission_type') == 'reactive')
            prefetch = sum(1 for e in log if e.get('admission_type') == 'prefetch')
            other = len(log) - reactive - prefetch

            print(f"\n  Pass {p}: {len(log)} total admissions")
            print(f"    Reactive: {reactive} ({reactive/len(log)*100:.1f}%)")
            print(f"    Prefetch: {prefetch} ({prefetch/len(log)*100:.1f}%)")
            print(f"    Other:    {other}")

            # Check cloud scores distribution
            scores = [e.get('cloud_score', 0) for e in log if e.get('cloud_scores')]
            if not scores:
                scores = [e.get('cloud_score', 0) for e in log if e.get('cloud_score')]

            # Check anchor IDs
            anchor_ids = set(e.get('anchor_id', -1) for e in log)
            print(f"    Unique anchor IDs: {len(anchor_ids)}")

        except FileNotFoundError:
            print(f"\n  Pass {p}: NO ADMISSION LOG")

# Load reuse logs
print(f"\n{'='*80}")
print(f"REUSE LOG ANALYSIS")
print(f"{'='*80}")

for run_name, run_dir in [
    ("Consensus", "benchmark/results/consensus_fixes/consensus_fixes_mp3"),
    ("Decoupled", "benchmark/results/decoupled_phases_gate090"),
]:
    print(f"\n  {run_name}:")
    for p in [1, 2, 3]:
        try:
            with open(f"{run_dir}/pass{p}_reuse_log.json") as f:
                log = json.load(f)

            tier1_reuse = sum(1 for e in log if e.get('source') == 'tier1_permanent')
            tier2_reuse = sum(1 for e in log if e.get('source') == 'tier2_dynamic')
            tier3_fallback = sum(1 for e in log if e.get('source') in ['tier3_cloud', 'cloud'])
            other = len(log) - tier1_reuse - tier2_reuse - tier3_fallback

            print(f"    Pass {p}: {len(log)} queries, T1={tier1_reuse} T2={tier2_reuse} T3={tier3_fallback} other={other}")

        except FileNotFoundError:
            print(f"    Pass {p}: NO REUSE LOG")