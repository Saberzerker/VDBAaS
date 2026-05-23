"""
Deep dive part 5: Final root cause analysis.

The T2 result comparison shows 0% different for queries both runs serve from T2.
So the quality gap MUST come from routing differences (T3 vs T2).

Let me quantify exactly which queries differ and by how much.
"""
import json

# Load reuse logs
consensus_reuse = json.load(open("benchmark/results/consensus_fixes/consensus_fixes_mp3/pass3_reuse_log.json"))
decoupled_reuse = json.load(open("benchmark/results/decoupled_phases_gate090/pass3_reuse_log.json"))

# Build per-query maps
c_map = {}
for e in consensus_reuse:
    qid = e.get('query_id', '')
    c_map[qid] = e

d_map = {}
for e in decoupled_reuse:
    qid = e.get('query_id', '')
    d_map[qid] = e

# Categorize all queries
both_t2 = []
c_t3_d_t2 = []  # consensus cloud, decoupled local
c_t2_d_t3 = []  # consensus local, decoupled cloud
both_t3 = []
both_t1 = []
other = []

for qid in c_map:
    if qid not in d_map:
        continue
    c_src = c_map[qid].get('source', '')
    d_src = d_map[qid].get('source', '')

    if c_src == 'tier2_dynamic' and d_src == 'tier2_dynamic':
        both_t2.append(qid)
    elif c_src in ['tier3_cloud', 'cloud'] and d_src == 'tier2_dynamic':
        c_t3_d_t2.append(qid)
    elif c_src == 'tier2_dynamic' and d_src in ['tier3_cloud', 'cloud']:
        c_t2_d_t3.append(qid)
    elif c_src in ['tier3_cloud', 'cloud'] and d_src in ['tier3_cloud', 'cloud']:
        both_t3.append(qid)
    elif c_src == 'tier1_permanent' or d_src == 'tier1_permanent':
        both_t1.append(qid)
    else:
        other.append(qid)

print("=" * 80)
print("ROUTING DIFFERENCES BETWEEN CONSENSUS AND DECOUPLED (P3)")
print("=" * 80)
print(f"  Both T2:     {len(both_t2)}")
print(f"  Both T3:     {len(both_t3)}")
print(f"  Both T1:     {len(both_t1)}")
print(f"  C=T3, D=T2:  {len(c_t3_d_t2)} (consensus cloud, decoupled local)")
print(f"  C=T2, D=T3:  {len(c_t2_d_t3)} (consensus local, decoupled cloud)")
print(f"  Other:       {len(other)}")
print()
print(f"  Net cloud loss: {len(c_t3_d_t2) - len(c_t2_d_t3)} queries")
print()

# The 11 queries that lost cloud are the primary quality gap
# But 11 queries * even 0.5 nDCG loss / 500 = 0.011
# Actual gap is 0.0185
# So there must be quality differences WITHIN T2 results too

# Wait - the reuse log has 1500 entries (all 3 passes), not just P3
# Let me check if the reuse log is cumulative
print("Reuse log structure check:")
print(f"  Consensus P3 reuse entries: {len(consensus_reuse)}")
print(f"  Decoupled P3 reuse entries: {len(decoupled_reuse)}")

# Check if entries are unique per query
c_qids = [e.get('query_id', '') for e in consensus_reuse]
d_qids = [e.get('query_id', '') for e in decoupled_reuse]
print(f"  Consensus unique query IDs: {len(set(c_qids))}")
print(f"  Decoupled unique query IDs: {len(set(d_qids))}")

# The reuse log is cumulative across passes!
# 500 queries * 3 passes = 1500 entries
# But we only want P3 (the last 500)
# Let me check the query IDs
print()
print("First 5 consensus query IDs:")
for qid in c_qids[:5]:
    print(f"  {qid}")
print("Last 5 consensus query IDs:")
for qid in c_qids[-5:]:
    print(f"  {qid}")

# The reuse log is pass-accumulated. For P3 comparison, we need
# only the last 500 entries (or entries with pass=3)
# Check if there's a pass field
print()
print("Sample entry keys:", list(consensus_reuse[0].keys()) if consensus_reuse else "empty")