"""
Deep dive part 4: The T2 content difference.

Key finding: 88% of the quality gap comes from different T2 content,
not from T3->T2 routing changes.

The admission logs show:
  Consensus P3: 451 predictive + 317 reactive = 768 total
  Decoupled P3: 428 predictive + 305 reactive = 733 total

"Predictive" admissions are from the prefetch pipeline.
"Reactive" admissions are from cloud results cached after serving.

The consensus has 23 more predictive and 12 more reactive admissions.
That's 35 more vectors in T2.

But wait - prefetch=0 in both runs! So "predictive" must mean something
else in the admission log. Let me check.
"""
import json

# Check what "predictive" means in the admission log
for run_name, run_dir in [
    ("Consensus", "benchmark/results/consensus_fixes/consensus_fixes_mp3"),
    ("Decoupled", "benchmark/results/decoupled_phases_gate090"),
]:
    print(f"\n=== {run_name} P3: Sample admissions ===")
    with open(f"{run_dir}/pass3_admission_log.json") as f:
        log = json.load(f)

    # Show first few of each type
    for atype in ['reactive', 'predictive']:
        entries = [e for e in log if e.get('admission_type') == atype]
        if entries:
            print(f"\n  {atype} (first 3):")
            for e in entries[:3]:
                print(f"    {e}")

# Now check: are the same doc_ids being admitted?
print(f"\n{'='*80}")
print("DOC ID OVERLAP ANALYSIS")
print(f"{'='*80}")

consensus_log = json.load(open("benchmark/results/consensus_fixes/consensus_fixes_mp3/pass3_admission_log.json"))
decoupled_log = json.load(open("benchmark/results/decoupled_phases_gate090/pass3_admission_log.json"))

consensus_ids = set(e.get('doc_id', '') for e in consensus_log)
decoupled_ids = set(e.get('doc_id', '') for e in decoupled_log)

overlap = consensus_ids & decoupled_ids
consensus_only = consensus_ids - decoupled_ids
decoupled_only = decoupled_ids - consensus_ids

print(f"  Consensus unique doc IDs: {len(consensus_ids)}")
print(f"  Decoupled unique doc IDs: {len(decoupled_ids)}")
print(f"  Overlap: {len(overlap)} ({len(overlap)/len(consensus_ids)*100:.1f}% of consensus)")
print(f"  Consensus-only: {len(consensus_only)}")
print(f"  Decoupled-only: {len(decoupled_only)}")

# Check: are the consensus-only docs higher quality?
# We can't check quality directly, but we can check their cloud_scores
consensus_only_scores = [e.get('cloud_score', 0) for e in consensus_log
                         if e.get('doc_id', '') in consensus_only and e.get('cloud_score')]
decoupled_only_scores = [e.get('cloud_score', 0) for e in decoupled_log
                         if e.get('doc_id', '') in decoupled_only and e.get('cloud_score')]

if consensus_only_scores:
    print(f"\n  Consensus-only docs avg cloud_score: {sum(consensus_only_scores)/len(consensus_only_scores):.4f}")
if decoupled_only_scores:
    print(f"  Decoupled-only docs avg cloud_score: {sum(decoupled_only_scores)/len(decoupled_only_scores):.4f}")

# The real question: which queries are affected by the different T2 content?
# Let's check the reuse log - for queries served from T2, are the doc_ids different?
print(f"\n{'='*80}")
print("T2 RESULT COMPARISON FOR SAME QUERIES")
print(f"{'='*80}")

consensus_reuse = json.load(open("benchmark/results/consensus_fixes/consensus_fixes_mp3/pass3_reuse_log.json"))
decoupled_reuse = json.load(open("benchmark/results/decoupled_phases_gate090/pass3_reuse_log.json"))

# Build result maps
consensus_results = {}
for e in consensus_reuse:
    qid = e.get('query_id', '')
    consensus_results[qid] = e

decoupled_results = {}
for e in decoupled_reuse:
    qid = e.get('query_id', '')
    decoupled_results[qid] = e

# Compare T2-served queries
different_results = 0
same_results = 0
for qid in consensus_results:
    if qid in decoupled_results:
        c = consensus_results[qid]
        d = decoupled_results[qid]
        if c.get('source') == 'tier2_dynamic' and d.get('source') == 'tier2_dynamic':
            c_ids = set(str(x) for x in c.get('result_ids', []))
            d_ids = set(str(x) for x in d.get('result_ids', []))
            if c_ids != d_ids:
                different_results += 1
            else:
                same_results += 1

print(f"  Both T2-served queries: {different_results + same_results}")
print(f"  Same result IDs: {same_results}")
print(f"  Different result IDs: {different_results}")
print(f"  % different: {different_results/(different_results+same_results)*100:.1f}%")