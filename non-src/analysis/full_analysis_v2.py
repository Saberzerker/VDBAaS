"""
Full analysis - fixed delta keys.
"""
import json

runs = {
    "Consensus": "benchmark/results/consensus_fixes/consensus_fixes_mp3",
    "Decoupled": "benchmark/results/decoupled_phases_gate090",
    "Fix_AC": "benchmark/results/fix_ac_quality_floor_query_count_gate090",
    "ShadowCache": "benchmark/results/shadow_probe_cache_gate090",
}

# ═══════════════════════════════════════════════════════════════
# 5. PASS-BY-PASS PROGRESSION
# ═══════════════════════════════════════════════════════════════
print("=" * 90)
print("PASS-BY-PASS PROGRESSION")
print("=" * 90)

for name, run_dir in runs.items():
    with open(f"{run_dir}/multipass_results.json") as f:
        results = json.load(f)
    print(f"\n  {name}:")
    print(f"    {'Pass':<6} {'nDCG@5':>8} {'MRR@5':>8} {'Recall':>8} {'Local%':>8} {'Lat':>8} {'Anchors':>8} {'Cache':>8}")
    for p in results["passes"]:
        print(f"    {p['pass']:<6} {p['nDCG@5']:>8.4f} {p['MRR@5']:>8.4f} {p['Recall@5']:>8.4f} "
              f"{p['local_hit_pct']:>7.1f}% {p['avg_latency_ms']:>7.1f}ms {p['anchors_total']:>8} {p['cache_size']:>8}")
    # Compute delta manually
    p1, p3 = results["passes"][0], results["passes"][2]
    print(f"    Delta: nDCG {p3['nDCG@5']-p1['nDCG@5']:+.4f}  MRR {p3['MRR@5']-p1['MRR@5']:+.4f}  "
          f"Recall {p3['Recall@5']-p1['Recall@5']:+.4f}  Local {p3['local_hit_pct']-p1['local_hit_pct']:+.1f}%")

# ═══════════════════════════════════════════════════════════════
# 6. ADMISSION TYPE SHIFT
# ═══════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("ADMISSION TYPE SHIFT: Shadow probe caching changes reactive/predictive ratio")
print("=" * 90)

for name, run_dir in runs.items():
    with open(f"{run_dir}/pass3_admission_log.json") as f:
        log = json.load(f)
    reactive = sum(1 for e in log if e.get('admission_type') == 'reactive')
    predictive = sum(1 for e in log if e.get('admission_type') == 'predictive')
    total = reactive + predictive
    print(f"  {name:<15}: reactive={reactive} ({reactive/total*100:.1f}%)  predictive={predictive} ({predictive/total*100:.1f}%)  total={total}")

# ═══════════════════════════════════════════════════════════════
# 7. THE 11 PROBLEM QUERIES
# ═══════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("THE 11 PROBLEM QUERIES: routing across all runs")
print("=" * 90)

PROBLEM_QUERIES = [
    "QReCC-6-3", "QReCC-8-4", "QReCC-11-1", "QReCC-18-6",
    "QReCC-21-3", "QReCC-23-8", "QReCC-33-7", "QReCC-46-1",
    "QReCC-53-2", "QReCC-57-1", "QReCC-63-7",
]

reuse_data = {}
for name, run_dir in runs.items():
    with open(f"{run_dir}/pass3_reuse_log.json") as f:
        reuse = json.load(f)
    reuse_data[name] = {e['query_id']: e for e in reuse[1000:]}

print(f"\n  {'Query':<15} {'Consensus':<20} {'Decoupled':<20} {'Fix_AC':<20} {'ShadowCache':<20}")
print(f"  {'-'*95}")
for qid in PROBLEM_QUERIES:
    row = f"  {qid:<15}"
    for name in runs:
        src = reuse_data[name].get(qid, {}).get('source', 'N/A')
        # Shorten source name
        src_short = src.replace('tier2_dynamic', 'T2').replace('tier3_cloud', 'T3').replace('tier1_permanent', 'T1').replace('cloud', 'T3')
        row += f" {src_short:<20}"
    print(row)

# Count how many are still T2 in ShadowCache (vs T3 in Consensus)
still_problem = 0
fixed_to_t3 = 0
for qid in PROBLEM_QUERIES:
    c_src = reuse_data["Consensus"].get(qid, {}).get('source', '')
    sc_src = reuse_data["ShadowCache"].get(qid, {}).get('source', '')
    if c_src in ['tier3_cloud', 'cloud'] and sc_src == 'tier2_dynamic':
        still_problem += 1
    elif c_src in ['tier3_cloud', 'cloud'] and sc_src in ['tier3_cloud', 'cloud']:
        fixed_to_t3 += 1

print(f"\n  Still T2 (problem): {still_problem}/11")
print(f"  Now T3 (fixed):    {fixed_to_t3}/11")

# ═══════════════════════════════════════════════════════════════
# 8. ANCHOR ANALYSIS
# ═══════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("ANCHOR ANALYSIS")
print("=" * 90)

for name, run_dir in runs.items():
    with open(f"{run_dir}/multipass_results.json") as f:
        results = json.load(f)
    p3 = results["passes"][2]
    print(f"\n  {name}:")
    print(f"    Total: {p3['anchors_total']}  Strong: {p3['anchors_strong']}  Medium: {p3['anchors_medium']}  Weak: {p3['anchors_weak']}  Dormant: {p3['anchors_dormant']}")

# ═══════════════════════════════════════════════════════════════
# 9. KEY COMPARISON TABLE
# ═══════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("KEY COMPARISON TABLE (P3)")
print("=" * 90)
print(f"\n  {'Metric':<20} {'Consensus':>12} {'Decoupled':>12} {'Fix_AC':>12} {'ShadowCache':>12}")
print(f"  {'-'*68}")

metrics = [
    ("nDCG@5", "nDCG@5"),
    ("MRR@5", "MRR@5"),
    ("Recall@5", "Recall@5"),
    ("Local%", "local_hit_pct"),
    ("T2%", "tier2_pct"),
    ("T3%", "tier3_pct"),
    ("Avg Latency", "avg_latency_ms"),
    ("p50 Latency", "p50_latency_ms"),
    ("Anchors", "anchors_total"),
    ("Strong anchors", "anchors_strong"),
    ("Cache size", "cache_size"),
]

for label, key in metrics:
    row = f"  {label:<20}"
    for name in runs:
        with open(f"{runs[name]}/multipass_results.json") as f:
            results = json.load(f)
        val = results["passes"][2][key]
        if key in ["nDCG@5", "MRR@5", "Recall@5"]:
            row += f" {val:>12.4f}"
        elif key in ["local_hit_pct", "tier2_pct", "tier3_pct"]:
            row += f" {val:>11.1f}%"
        elif key in ["avg_latency_ms", "p50_latency_ms"]:
            row += f" {val:>10.1f}ms"
        else:
            row += f" {val:>12}"
    print(row)

# Admission types
print(f"\n  {'Reactive admissions':<20}", end="")
for name in runs:
    with open(f"{runs[name]}/pass3_admission_log.json") as f:
        log = json.load(f)
    r = sum(1 for e in log if e.get('admission_type') == 'reactive')
    print(f" {r:>12}", end="")
print()

print(f"  {'Predictive admissions':<20}", end="")
for name in runs:
    with open(f"{runs[name]}/pass3_admission_log.json") as f:
        log = json.load(f)
    p = sum(1 for e in log if e.get('admission_type') == 'predictive')
    print(f" {p:>12}", end="")
print()

print(f"\n  ShadowCache insight: reactive UP (397 vs 317 consensus), predictive DOWN (338 vs 451)")
print(f"  Shadow probes inject cloud ground truth into T2 reactively,")
print(f"  reducing reliance on Markov predictions. Better quality, less speculation.")
