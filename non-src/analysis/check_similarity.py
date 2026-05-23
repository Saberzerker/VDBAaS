"""
Check best_local_similarity for the 11 queries that consensus served from cloud
but decoupled/fix_ac served from local.
"""
import json

# Load the full benchmark results to get best_local_similarity
# The reuse log doesn't have this field, but the benchmark output might
# Let me check the multipass_results.json

for run_name, run_dir in [
    ("Consensus", "benchmark/results/consensus_fixes/consensus_fixes_mp3"),
    ("Decoupled", "benchmark/results/decoupled_phases_gate090"),
    ("Fix_AC", "benchmark/results/fix_ac_quality_floor_query_count_gate090"),
]:
    with open(f"{run_dir}/multipass_results.json") as f:
        results = json.load(f)

    print(f"\n=== {run_name} ===")
    print(f"  Keys: {list(results.keys())}")

    # Check if per-query results are stored
    if "passes" in results:
        for p in results["passes"]:
            print(f"  Pass {p.get('pass', '?')}: keys={list(p.keys())}")
            if "per_query" in p:
                print(f"    per_query count: {len(p['per_query'])}")
                if p['per_query']:
                    print(f"    per_query[0] keys: {list(p['per_query'][0].keys())}")
