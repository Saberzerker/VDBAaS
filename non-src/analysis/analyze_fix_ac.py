"""
The quality floor at 0.3 only triggered for 1 query.
The 11 problematic queries have best_local_similarity > 0.3.

Let me figure out what the actual similarity values are.
I'll modify the benchmark to log best_local_similarity per query,
then re-run just P3.

Actually, a better approach: the gate_best_cosine in the result dict
is the same as best_local_similarity. Let me check if the benchmark
stores per-query results anywhere.

Actually, the simplest approach: just lower the quality floor threshold
and see what happens. The 11 queries that consensus served from cloud
but fix_ac served from local have gate_best_cosine > 0.3 (since the
gate accepted them). But their cloud results are better.

The real issue is that Fix C (query-count calibration) didn't help
because the T2 content is STILL different from consensus.

Let me check: how many of the 115 different T2 queries are the same
between Decoupled and Fix_AC?
"""
import json

# Load reuse logs
decoupled_reuse = json.load(open("benchmark/results/decoupled_phases_gate090/pass3_reuse_log.json"))
fix_ac_reuse = json.load(open("benchmark/results/fix_ac_quality_floor_query_count_gate090/pass3_reuse_log.json"))
consensus_reuse = json.load(open("benchmark/results/consensus_fixes/consensus_fixes_mp3/pass3_reuse_log.json"))

d_p3 = decoupled_reuse[1000:]
f_p3 = fix_ac_reuse[1000:]
c_p3 = consensus_reuse[1000:]

d_map = {e['query_id']: e for e in d_p3}
f_map = {e['query_id']: e for e in f_p3}
c_map = {e['query_id']: e for e in c_p3}

# For T2-served queries in both Decoupled and Fix_AC,
# how many have the same topk?
same_df = 0
diff_df = 0
for qid in d_map:
    if qid not in f_map:
        continue
    d_src = d_map[qid].get('source', '')
    f_src = f_map[qid].get('source', '')
    if d_src == 'tier2_dynamic' and f_src == 'tier2_dynamic':
        d_topk = set(str(x) for x in d_map[qid].get('topk_ids', []))
        f_topk = set(str(x) for x in f_map[qid].get('topk_ids', []))
        if d_topk == f_topk:
            same_df += 1
        else:
            diff_df += 1

print(f"Decoupled vs Fix_AC T2-served queries:")
print(f"  Same topk: {same_df}")
print(f"  Different topk: {diff_df}")

# For T2-served queries in both Consensus and Fix_AC,
# how many have the same topk?
same_cf = 0
diff_cf = 0
for qid in c_map:
    if qid not in f_map:
        continue
    c_src = c_map[qid].get('source', '')
    f_src = f_map[qid].get('source', '')
    if c_src == 'tier2_dynamic' and f_src == 'tier2_dynamic':
        c_topk = set(str(x) for x in c_map[qid].get('topk_ids', []))
        f_topk = set(str(x) for x in f_map[qid].get('topk_ids', []))
        if c_topk == f_topk:
            same_cf += 1
        else:
            diff_cf += 1

print(f"\nConsensus vs Fix_AC T2-served queries:")
print(f"  Same topk: {same_cf}")
print(f"  Different topk: {diff_cf}")

# The T2 content is different because the Markov predictions differ.
# Let me check the admission logs for predictive admissions
for name, run_dir in [
    ("Consensus", "benchmark/results/consensus_fixes/consensus_fixes_mp3"),
    ("Decoupled", "benchmark/results/decoupled_phases_gate090"),
    ("Fix_AC", "benchmark/results/fix_ac_quality_floor_query_count_gate090"),
]:
    with open(f"{run_dir}/pass3_admission_log.json") as f:
        log = json.load(f)

    predictive = [e for e in log if e.get('admission_type') == 'predictive']
    reactive = [e for e in log if e.get('admission_type') == 'reactive']

    # Get unique doc IDs
    pred_ids = set(e.get('doc_id', '') for e in predictive)
    react_ids = set(e.get('doc_id', '') for e in reactive)

    print(f"\n{name}:")
    print(f"  Predictive: {len(predictive)} admissions, {len(pred_ids)} unique docs")
    print(f"  Reactive: {len(reactive)} admissions, {len(react_ids)} unique docs")
    print(f"  Total unique: {len(pred_ids | react_ids)}")

# Compare predictive doc IDs between runs
c_pred = set()
with open("benchmark/results/consensus_fixes/consensus_fixes_mp3/pass3_admission_log.json") as f:
    for e in json.load(f):
        if e.get('admission_type') == 'predictive':
            c_pred.add(e.get('doc_id', ''))

d_pred = set()
with open("benchmark/results/decoupled_phases_gate090/pass3_admission_log.json") as f:
    for e in json.load(f):
        if e.get('admission_type') == 'predictive':
            d_pred.add(e.get('doc_id', ''))

f_pred = set()
with open("benchmark/results/fix_ac_quality_floor_query_count_gate090/pass3_admission_log.json") as f:
    for e in json.load(f):
        if e.get('admission_type') == 'predictive':
            f_pred.add(e.get('doc_id', ''))

print(f"\nPredictive doc ID overlap:")
print(f"  Consensus & Decoupled: {len(c_pred & d_pred)} shared, {len(c_pred - d_pred)} C-only, {len(d_pred - c_pred)} D-only")
print(f"  Consensus & Fix_AC:    {len(c_pred & f_pred)} shared, {len(c_pred - f_pred)} C-only, {len(f_pred - c_pred)} F-only")
print(f"  Decoupled & Fix_AC:    {len(d_pred & f_pred)} shared, {len(d_pred - f_pred)} D-only, {len(f_pred - d_pred)} F-only")

print(f"\n=== KEY INSIGHT ===")
print(f"The T2 content is STILL different from consensus.")
print(f"Fix C (query-count calibration) changed the calibration trajectory")
print(f"but the Markov predictions still produce different T2 content.")
print(f"The root cause is that the Markov chain state depends on the")
print(f"ENTIRE session history, not just the calibration phase.")
print(f"")
print(f"Options:")
print(f"1. Seed the Markov chain with consensus predictions")
print(f"2. Increase T2 capacity to reduce eviction pressure")
print(f"3. Accept the gap and document it as architectural variance")
print(f"4. Try a higher quality floor (0.5 instead of 0.3)")
