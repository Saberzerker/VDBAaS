"""
Compare Fix A+C results to consensus and decoupled.
"""
import json

runs = {
    "Consensus": "benchmark/results/consensus_fixes/consensus_fixes_mp3",
    "Decoupled": "benchmark/results/decoupled_phases_gate090",
    "Fix_AC": "benchmark/results/fix_ac_quality_floor_query_count_gate090",
}

for name, run_dir in runs.items():
    with open(f"{run_dir}/pass3_admission_log.json") as f:
        log = json.load(f)

    types = {}
    for e in log:
        t = e.get('admission_type', 'MISSING')
        types[t] = types.get(t, 0) + 1

    print(f"\n=== {name} P3: Admission ===")
    print(f"  Types: {types}")

# Check quality floor rejections
fix_ac_reuse = json.load(open("benchmark/results/fix_ac_quality_floor_query_count_gate090/pass3_reuse_log.json"))
fix_ac_p3 = fix_ac_reuse[1000:]

# Count quality floor rejections
# The quality floor sets result["quality_floor_reject"] = True
# But the reuse log doesn't have this field...
# Let me check what fields the reuse log has
print(f"\nReuse log entry keys: {list(fix_ac_p3[0].keys())}")

# Compare routing
consensus_reuse = json.load(open("benchmark/results/consensus_fixes/consensus_fixes_mp3/pass3_reuse_log.json"))
consensus_p3 = consensus_reuse[1000:]

c_map = {e['query_id']: e for e in consensus_p3}
f_map = {e['query_id']: e for e in fix_ac_p3}

# Categorize routing differences
c_t3_f_t2 = []  # consensus cloud, fix_ac local
c_t2_f_t3 = []  # consensus local, fix_ac cloud
both_t2_diff = 0
both_t2_same = 0

for qid in c_map:
    if qid not in f_map:
        continue
    c_src = c_map[qid].get('source', '')
    f_src = f_map[qid].get('source', '')

    if c_src in ['tier3_cloud', 'cloud'] and f_src == 'tier2_dynamic':
        c_t3_f_t2.append(qid)
    elif c_src == 'tier2_dynamic' and f_src in ['tier3_cloud', 'cloud']:
        c_t2_f_t3.append(qid)
    elif c_src == 'tier2_dynamic' and f_src == 'tier2_dynamic':
        c_topk = set(str(x) for x in c_map[qid].get('topk_ids', []))
        f_topk = set(str(x) for x in f_map[qid].get('topk_ids', []))
        if c_topk == f_topk:
            both_t2_same += 1
        else:
            both_t2_diff += 1

print(f"\n=== Routing: Consensus vs Fix_AC ===")
print(f"  C=T3, F=T2:  {len(c_t3_f_t2)} (consensus cloud, fix_ac local)")
print(f"  C=T2, F=T3:  {len(c_t2_f_t3)} (consensus local, fix_ac cloud)")
print(f"  Both T2 same: {both_t2_same}")
print(f"  Both T2 diff: {both_t2_diff}")

# Also compare Decoupled vs Fix_AC
decoupled_reuse = json.load(open("benchmark/results/decoupled_phases_gate090/pass3_reuse_log.json"))
decoupled_p3 = decoupled_reuse[1000:]
d_map = {e['query_id']: e for e in decoupled_p3}

d_t3_f_t2 = []
d_t2_f_t3 = []
both_t2_diff_df = 0
both_t2_same_df = 0

for qid in d_map:
    if qid not in f_map:
        continue
    d_src = d_map[qid].get('source', '')
    f_src = f_map[qid].get('source', '')

    if d_src in ['tier3_cloud', 'cloud'] and f_src == 'tier2_dynamic':
        d_t3_f_t2.append(qid)
    elif d_src == 'tier2_dynamic' and f_src in ['tier3_cloud', 'cloud']:
        d_t2_f_t3.append(qid)
    elif d_src == 'tier2_dynamic' and f_src == 'tier2_dynamic':
        d_topk = set(str(x) for x in d_map[qid].get('topk_ids', []))
        f_topk = set(str(x) for x in f_map[qid].get('topk_ids', []))
        if d_topk == f_topk:
            both_t2_same_df += 1
        else:
            both_t2_diff_df += 1

print(f"\n=== Routing: Decoupled vs Fix_AC ===")
print(f"  D=T3, F=T2:  {len(d_t3_f_t2)} (decoupled cloud, fix_ac local)")
print(f"  D=T2, F=T3:  {len(d_t2_f_t3)} (decoupled local, fix_ac cloud)")
print(f"  Both T2 same: {both_t2_same_df}")
print(f"  Both T2 diff: {both_t2_diff_df}")

# The quality floor should have forced some queries to cloud
# that were previously served locally
print(f"\n=== Quality Floor Impact ===")
print(f"  Queries forced from local to cloud (D=T2, F=T3): {len(d_t2_f_t3)}")
if d_t2_f_t3:
    for qid in d_t2_f_t3[:10]:
        d_entry = d_map[qid]
        print(f"    {qid}: decoupled_sim={d_entry.get('t2_ids_in_topk', 'N/A')}")
