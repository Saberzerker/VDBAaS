"""
Deep dive part 3: Quantify the quality impact.

Key findings so far:
1. Prefetch = 0 in BOTH runs (not the cause of the gap)
2. Decoupled has 35 fewer cached vectors (733 vs 768)
3. Decoupled has 20 fewer T3 (cloud) results across 3 passes (223 vs 243)
4. The "other" category in admission logs is different (428 vs 451)

Let me check what "other" admissions are (not reactive, not prefetch).
"""
import json

# Check what "other" admission types exist
for run_name, run_dir in [
    ("Consensus", "benchmark/results/consensus_fixes/consensus_fixes_mp3"),
    ("Decoupled", "benchmark/results/decoupled_phases_gate090"),
]:
    print(f"\n=== {run_name} P3: Admission type breakdown ===")
    with open(f"{run_dir}/pass3_admission_log.json") as f:
        log = json.load(f)

    types = {}
    for e in log:
        t = e.get('admission_type', 'MISSING')
        types[t] = types.get(t, 0) + 1

    for t, count in sorted(types.items(), key=lambda x: -x[1]):
        print(f"  {t}: {count} ({count/len(log)*100:.1f}%)")

# Now check: what's the quality difference per-query?
# The reuse log tells us which tier served each query.
# If we can match queries to their relevance judgments,
# we can see which queries lost quality.

print(f"\n{'='*80}")
print("PER-QUERY QUALITY ANALYSIS")
print(f"{'='*80}")

# Load reuse logs for P3
for run_name, run_dir in [
    ("Consensus", "benchmark/results/consensus_fixes/consensus_fixes_mp3"),
    ("Decoupled", "benchmark/results/decoupled_phases_gate090"),
]:
    with open(f"{run_dir}/pass3_reuse_log.json") as f:
        log = json.load(f)

    # Count by source
    t3_queries = [e for e in log if e.get('source') in ['tier3_cloud', 'cloud']]
    t2_queries = [e for e in log if e.get('source') == 'tier2_dynamic']
    t1_queries = [e for e in log if e.get('source') == 'tier1_permanent']

    print(f"\n  {run_name} P3 reuse:")
    print(f"    T1: {len(t1_queries)} queries")
    print(f"    T2: {len(t2_queries)} queries")
    print(f"    T3: {len(t3_queries)} queries")

    # Check T3 query IDs
    if t3_queries:
        t3_ids = set(e.get('query_id', '') for e in t3_queries)
        print(f"    T3 unique query IDs: {len(t3_ids)}")

# Compare: which queries are T3 in consensus but T2 in decoupled?
# These are the queries that lost quality.
print(f"\n{'='*80}")
print("QUERIES THAT CHANGED FROM T3->T2 (lost cloud quality)")
print(f"{'='*80}")

consensus_log = json.load(open("benchmark/results/consensus_fixes/consensus_fixes_mp3/pass3_reuse_log.json"))
decoupled_log = json.load(open("benchmark/results/decoupled_phases_gate090/pass3_reuse_log.json"))

# Build source maps per query
consensus_sources = {}
for e in consensus_log:
    qid = e.get('query_id', '')
    consensus_sources[qid] = e.get('source', '')

decoupled_sources = {}
for e in decoupled_log:
    qid = e.get('query_id', '')
    decoupled_sources[qid] = e.get('source', '')

# Find queries that changed from T3 to T2
t3_to_t2 = []
t2_to_t3 = []
for qid in consensus_sources:
    if qid in decoupled_sources:
        c_src = consensus_sources[qid]
        d_src = decoupled_sources[qid]
        if c_src in ['tier3_cloud', 'cloud'] and d_src == 'tier2_dynamic':
            t3_to_t2.append(qid)
        elif c_src == 'tier2_dynamic' and d_src in ['tier3_cloud', 'cloud']:
            t2_to_t3.append(qid)

print(f"  Queries T3->T2 (lost cloud): {len(t3_to_t2)}")
print(f"  Queries T2->T3 (gained cloud): {len(t2_to_t3)}")
print(f"  Net cloud loss: {len(t3_to_t2) - len(t2_to_t3)}")

if t3_to_t2:
    print(f"\n  Sample T3->T2 queries (first 10):")
    for qid in t3_to_t2[:10]:
        print(f"    {qid}")

# Quantify: if each T3->T2 query lost ~0.1 nDCG, total impact
# With 20 net cloud losses and ~0.1 nDCG per query:
# Total nDCG loss ~ 20 * 0.1 / 500 = 0.004
# But actual loss is 0.0185, so there must be more going on
print(f"\n  Estimated nDCG impact if each T3->T2 query loses 0.1:")
print(f"    {len(t3_to_t2) - len(t2_to_t3)} queries * 0.1 / 500 = {(len(t3_to_t2) - len(t2_to_t3)) * 0.1 / 500:.4f}")
print(f"  Actual nDCG gap: 0.0185")
print(f"  -> T3->T2 changes explain only ~{((len(t3_to_t2) - len(t2_to_t3)) * 0.1 / 500) / 0.0185 * 100:.0f}% of the gap")
print(f"  -> The remaining gap is from DIFFERENT local results (T2 content differs)")