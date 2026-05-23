"""
Full analysis of shadow_probe_cache run vs consensus baseline.
Anchor stats, admission types, routing, T2 content overlap, per-phase breakdown.
"""
import json
import numpy as np

runs = {
    "Consensus": "benchmark/results/consensus_fixes/consensus_fixes_mp3",
    "Decoupled": "benchmark/results/decoupled_phases_gate090",
    "Fix_AC": "benchmark/results/fix_ac_quality_floor_query_count_gate090",
    "ShadowCache": "benchmark/results/shadow_probe_cache_gate090",
}

# ═══════════════════════════════════════════════════════════════
# 1. SUMMARY METRICS
# ═══════════════════════════════════════════════════════════════
print("=" * 90)
print("1. SUMMARY METRICS (P3)")
print("=" * 90)

for name, run_dir in runs.items():
    with open(f"{run_dir}/multipass_results.json") as f:
        results = json.load(f)
    p3 = results["passes"][2]
    print(f"\n  {name}:")
    print(f"    nDCG@5={p3['nDCG@5']:.4f}  MRR@5={p3['MRR@5']:.4f}  Recall@5={p3['Recall@5']:.4f}")
    print(f"    Local={p3['local_hit_pct']:.1f}%  T1={p3['tier1_pct']:.1f}%  T2={p3['tier2_pct']:.1f}%  T3={p3['tier3_pct']:.1f}%")
    print(f"    Latency: avg={p3['avg_latency_ms']:.1f}ms  p50={p3['p50_latency_ms']:.1f}ms")
    print(f"    Anchors: {p3['anchors_total']} total, {p3['anchors_strong']} strong, {p3['anchors_medium']} medium, {p3['anchors_weak']} weak, {p3['anchors_dormant']} dormant")
    print(f"    Cache: {p3['cache_size']} entries")

# ═══════════════════════════════════════════════════════════════
# 2. ADMISSION ANALYSIS
# ═══════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("2. ADMISSION ANALYSIS (P3)")
print("=" * 90)

for name, run_dir in runs.items():
    with open(f"{run_dir}/pass3_admission_log.json") as f:
        log = json.load(f)

    types = {}
    for e in log:
        t = e.get('admission_type', 'MISSING')
        types[t] = types.get(t, 0) + 1

    predictive = [e for e in log if e.get('admission_type') == 'predictive']
    reactive = [e for e in log if e.get('admission_type') == 'reactive']

    pred_ids = set(e.get('doc_id', '') for e in predictive)
    react_ids = set(e.get('doc_id', '') for e in reactive)

    # Anchor distribution for predictive
    pred_by_anchor = {}
    for e in predictive:
        aid = e.get('anchor_id', -1)
        pred_by_anchor[aid] = pred_by_anchor.get(aid, 0) + 1

    top_anchors = sorted(pred_by_anchor.items(), key=lambda x: -x[1])[:5]

    print(f"\n  {name}:")
    print(f"    Types: {types}")
    print(f"    Predictive: {len(predictive)} admissions, {len(pred_ids)} unique docs")
    print(f"    Reactive:   {len(reactive)} admissions, {len(react_ids)} unique docs")
    print(f"    Total unique in T2: {len(pred_ids | react_ids)}")
    print(f"    Predictive top anchors: {top_anchors}")

# ═══════════════════════════════════════════════════════════════
# 3. T2 CONTENT OVERLAP
# ═══════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("3. T2 CONTENT OVERLAP (P3)")
print("=" * 90)

all_pred_ids = {}
all_react_ids = {}
for name, run_dir in runs.items():
    with open(f"{run_dir}/pass3_admission_log.json") as f:
        log = json.load(f)
    all_pred_ids[name] = set(e.get('doc_id', '') for e in log if e.get('admission_type') == 'predictive')
    all_react_ids[name] = set(e.get('doc_id', '') for e in log if e.get('admission_type') == 'reactive')

# Pairwise overlap
run_names = list(runs.keys())
for i in range(len(run_names)):
    for j in range(i+1, len(run_names)):
        n1, n2 = run_names[i], run_names[j]
        p1, p2 = all_pred_ids[n1], all_pred_ids[n2]
        r1, r2 = all_react_ids[n1], all_react_ids[n2]
        t1, t2 = p1 | r1, p2 | r2

        pred_shared = len(p1 & p2)
        pred_only1 = len(p1 - p2)
        pred_only2 = len(p2 - p1)
        react_shared = len(r1 & r2)
        total_shared = len(t1 & t2)

        print(f"\n  {n1} vs {n2}:")
        print(f"    Predictive: {pred_shared} shared, {pred_only1} {n1}-only, {pred_only2} {n2}-only")
        print(f"    Reactive:   {react_shared} shared, {len(r1 - r2)} {n1}-only, {len(r2 - r1)} {n2}-only")
        print(f"    Total:      {total_shared} shared of {len(t1)}+{len(t2)} = {total_shared/max(len(t1),len(t2))*100:.1f}% overlap")

# ═══════════════════════════════════════════════════════════════
# 4. ROUTING COMPARISON
# ═══════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("4. ROUTING COMPARISON (P3)")
print("=" * 90)

reuse_data = {}
for name, run_dir in runs.items():
    with open(f"{run_dir}/pass3_reuse_log.json") as f:
        reuse = json.load(f)
    reuse_data[name] = reuse[1000:]  # P3 only

# Compare ShadowCache vs Consensus
for ref_name in ["Consensus", "Decoupled"]:
    sc_map = {e['query_id']: e for e in reuse_data["ShadowCache"]}
    ref_map = {e['query_id']: e for e in reuse_data[ref_name]}

    both_t2_same = 0
    both_t2_diff = 0
    ref_t3_sc_t2 = 0
    ref_t2_sc_t3 = 0
    both_t3 = 0
    both_t1 = 0

    for qid in ref_map:
        if qid not in sc_map:
            continue
        r_src = ref_map[qid].get('source', '')
        s_src = sc_map[qid].get('source', '')

        if r_src == 'tier2_dynamic' and s_src == 'tier2_dynamic':
            r_topk = set(str(x) for x in ref_map[qid].get('topk_ids', []))
            s_topk = set(str(x) for x in sc_map[qid].get('topk_ids', []))
            if r_topk == s_topk:
                both_t2_same += 1
            else:
                both_t2_diff += 1
        elif r_src in ['tier3_cloud', 'cloud'] and s_src == 'tier2_dynamic':
            ref_t3_sc_t2 += 1
        elif r_src == 'tier2_dynamic' and s_src in ['tier3_cloud', 'cloud']:
            ref_t2_sc_t3 += 1
        elif r_src in ['tier3_cloud', 'cloud'] and s_src in ['tier3_cloud', 'cloud']:
            both_t3 += 1
        elif 'tier1' in r_src or 'tier1' in s_src:
            both_t1 += 1

    print(f"\n  ShadowCache vs {ref_name}:")
    print(f"    Both T2 same topk:  {both_t2_same}")
    print(f"    Both T2 diff topk:  {both_t2_diff}")
    print(f"    {ref_name}=T3, SC=T2: {ref_t3_sc_t2}")
    print(f"    {ref_name}=T2, SC=T3: {ref_t2_sc_t3}")
    print(f"    Both T3:            {both_t3}")
    print(f"    T1 involved:        {both_t1}")

# ═══════════════════════════════════════════════════════════════
# 5. PASS-BY-PASS PROGRESSION
# ═══════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("5. PASS-BY-PASS PROGRESSION")
print("=" * 90)

for name, run_dir in runs.items():
    with open(f"{run_dir}/multipass_results.json") as f:
        results = json.load(f)
    print(f"\n  {name}:")
    print(f"    {'Pass':<6} {'nDCG@5':>8} {'MRR@5':>8} {'Recall':>8} {'Local%':>8} {'Lat':>8} {'Anchors':>8} {'Cache':>8}")
    for p in results["passes"]:
        print(f"    {p['pass']:<6} {p['nDCG@5']:>8.4f} {p['MRR@5']:>8.4f} {p['Recall@5']:>8.4f} "
              f"{p['local_hit_pct']:>7.1f}% {p['avg_latency_ms']:>7.1f}ms {p['anchors_total']:>8} {p['cache_size']:>8}")
    d = results["delta"]
    print(f"    Delta: nDCG {d['nDCG@5']:+.4f}  MRR {d['MRR@5']:+.4f}  Recall {d['Recall@5']:+.4f}  Local {d['local_hit_pct']:+.1f}%")

# ═══════════════════════════════════════════════════════════════
# 6. SHADOW PROBE CACHE IMPACT
# ═══════════════════════════════════════════════════════════════
print(f"\n{'=' * 90}")
print("6. KEY INSIGHT: SHADOW PROBE CACHE vs CONSENSUS")
print("=" * 90)

sc_pred = all_pred_ids["ShadowCache"]
c_pred = all_pred_ids["Consensus"]
sc_react = all_react_ids["ShadowCache"]
c_react = all_react_ids["Consensus"]

print(f"\n  ShadowCache has {len(sc_pred)} predictive docs vs Consensus {len(c_pred)}")
print(f"  ShadowCache has {len(sc_react)} reactive docs vs Consensus {len(c_react)}")
print(f"  Predictive overlap: {len(sc_pred & c_pred)} / {max(len(sc_pred), len(c_pred))} = {len(sc_pred & c_pred)/max(len(sc_pred), len(c_pred))*100:.1f}%")
print(f"  Reactive overlap:   {len(sc_react & c_react)} / {max(len(sc_react), len(c_react))} = {len(sc_react & c_react)/max(len(sc_react), len(c_react))*100:.1f}%")

# The 11 problem queries
PROBLEM_QUERIES = {
    "QReCC-6-3", "QReCC-8-4", "QReCC-11-1", "QReCC-18-6",
    "QReCC-21-3", "QReCC-23-8", "QReCC-33-7", "QReCC-46-1",
    "QReCC-53-2", "QReCC-57-1", "QReCC-63-7",
}

c_map = {e['query_id']: e for e in reuse_data["Consensus"]}
sc_map = {e['query_id']: e for e in reuse_data["ShadowCache"]}

still_problem = 0
fixed = 0
for qid in PROBLEM_QUERIES:
    c_src = c_map.get(qid, {}).get('source', '')
    sc_src = sc_map.get(qid, {}).get('source', '')
    if c_src in ['tier3_cloud', 'cloud'] and sc_src == 'tier2_dynamic':
        still_problem += 1
    else:
        fixed += 1

print(f"\n  Of 11 original problem queries (consensus=cloud, decoupled=local):")
print(f"    Still served from T2 in ShadowCache: {still_problem}")
print(f"    Now served from cloud or different:  {fixed}")

# Check each one
print(f"\n  Per-query routing for 11 problem queries:")
for qid in sorted(PROBLEM_QUERIES):
    c_src = c_map.get(qid, {}).get('source', 'N/A')
    sc_src = sc_map.get(qid, {}).get('source', 'N/A')
    d_src = {e['query_id']: e for e in reuse_data["Decoupled"]}.get(qid, {}).get('source', 'N/A')
    marker = "FIXED" if c_src in ['tier3_cloud', 'cloud'] and sc_src != 'tier2_dynamic' else ""
    if c_src in ['tier3_cloud', 'cloud'] and sc_src == 'tier2_dynamic':
        marker = "STILL PROBLEM"
    print(f"    {qid}: Consensus={c_src:<20} Decoupled={d_src:<20} ShadowCache={sc_src:<20} {marker}")
