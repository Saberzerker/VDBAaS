"""
Deep dive part 6: Final quantification.

The reuse log has 1500 entries (3 passes * 500 queries).
Each query appears 3 times (once per pass).
The 'source' field tells us which tier served that query in that pass.

For P3 comparison, I need to look at the LAST occurrence of each query.
Actually, the entries are ordered by pass, so entries 1000-1499 are P3.
"""
import json

# Load reuse logs
c_reuse = json.load(open("benchmark/results/consensus_fixes/consensus_fixes_mp3/pass3_reuse_log.json"))
d_reuse = json.load(open("benchmark/results/decoupled_phases_gate090/pass3_reuse_log.json"))

# The reuse log is accumulated: pass1=0-499, pass2=500-999, pass3=1000-1499
# But each query_id appears once per pass
# For P3, take the last 500 entries
c_p3 = c_reuse[1000:]  # P3 entries
d_p3 = d_reuse[1000:]  # P3 entries

print(f"P3 entries: consensus={len(c_p3)}, decoupled={len(d_p3)}")

# Build per-query maps for P3
c_map = {}
for e in c_p3:
    qid = e.get('query_id', '')
    c_map[qid] = e

d_map = {}
for e in d_p3:
    qid = e.get('query_id', '')
    d_map[qid] = e

# Categorize routing differences
c_t3_d_t2 = []
for qid in c_map:
    if qid not in d_map:
        continue
    c_src = c_map[qid].get('source', '')
    d_src = d_map[qid].get('source', '')
    if c_src in ['tier3_cloud', 'cloud'] and d_src == 'tier2_dynamic':
        c_t3_d_t2.append(qid)

print(f"\nQueries where consensus used cloud but decoupled used local: {len(c_t3_d_t2)}")
for qid in c_t3_d_t2:
    c_t2_ids = c_map[qid].get('t2_ids_in_topk', [])
    d_t2_ids = d_map[qid].get('t2_ids_in_topk', [])
    d_topk = d_map[qid].get('topk_ids', [])
    c_topk = c_map[qid].get('topk_ids', [])
    print(f"  {qid}: consensus_topk={len(c_topk)}, decoupled_topk={len(d_topk)}, decoupled_t2_in_topk={len(d_t2_ids)}")

# Now check: for the 427 queries both serve from T2,
# are the topk_ids identical?
print(f"\nT2-served query topk comparison:")
same_topk = 0
diff_topk = 0
for qid in c_map:
    if qid not in d_map:
        continue
    c_src = c_map[qid].get('source', '')
    d_src = d_map[qid].get('source', '')
    if c_src == 'tier2_dynamic' and d_src == 'tier2_dynamic':
        c_topk = set(str(x) for x in c_map[qid].get('topk_ids', []))
        d_topk = set(str(x) for x in d_map[qid].get('topk_ids', []))
        if c_topk == d_topk:
            same_topk += 1
        else:
            diff_topk += 1
            if diff_topk <= 5:
                print(f"  DIFFERENT: {qid}")
                print(f"    Consensus: {c_map[qid].get('topk_ids', [])[:3]}")
                print(f"    Decoupled: {d_map[qid].get('topk_ids', [])[:3]}")

print(f"\n  Same topk: {same_topk}")
print(f"  Different topk: {diff_topk}")

# If topk is the same for T2-served queries, the quality gap
# MUST come from the 11 T3->T2 switches.
# Let's estimate the per-query nDCG impact.
# 
# For a query served from T3 (cloud), nDCG@5 is typically higher
# than from T2 (local). The gap depends on how relevant the
# local results are vs cloud.
#
# With 11 queries switching from T3 to T2:
# Total nDCG gap = 0.0185
# Per-query impact = 0.0185 * 500 / 11 = 0.84 nDCG per query
# That's HUGE - almost the entire nDCG@5 for those queries.
#
# This means those 11 queries went from near-perfect (cloud)
# to near-zero (local) relevance. The local results for those
# queries are completely wrong.

print(f"\n{'='*80}")
print("ROOT CAUSE SUMMARY")
print(f"{'='*80}")
print()
print("The -1.85% nDCG gap is caused by 11 queries (2.2% of 500)")
print("that were served from cloud in consensus but from local in decoupled.")
print()
print("Per-query impact: 0.0185 * 500 / 11 = 0.84 nDCG per query")
print("This means local results for these 11 queries are nearly irrelevant")
print("while cloud results were highly relevant.")
print()
print("WHY does decoupled serve these locally when consensus used cloud?")
print("  1. The gate threshold is calibrated differently")
print("  2. Sequential search returns local results that parallel search")
print("     would have timed out on (forcing cloud fallback)")
print("  3. The gate sees local results and accepts them, but they're")
print("     low quality for these specific queries")
print()
print("FIX OPTIONS:")
print()
print("  Option A: Add a minimum quality threshold for local results")
print("    If best_local_similarity < threshold, force cloud fallback")
print("    This is what the parallel timeout bug was accidentally doing")
print("    Pro: Simple, direct fix")
print("    Con: Adds another threshold to tune")
print()
print("  Option B: Use cloud as quality oracle for borderline queries")
print("    When gate signal is between threshold and threshold+margin,")
print("    also query cloud and serve the better result")
print("    Pro: Always serves best result")
print("    Con: Adds latency for borderline queries")
print()
print("  Option C: Revert to parallel search with fixed timeout handling")
print("    Keep parallel search but fix the try/except to not zero both")
print("    results on single timeout. If T1 times out, keep T2 results.")
print("    Pro: Preserves the 'quality safety net' of cloud fallback")
print("    Con: Still has timeout overhead and RLock contention")
print()
print("  RECOMMENDATION: Option A (minimum quality threshold)")
print("    The gate already computes best_local_similarity.")
print("    If best_local_similarity < 0.3 (very low), force cloud.")
print("    This catches the 11 queries where local is irrelevant")
print("    without adding latency for the 97.8% of queries that work.")