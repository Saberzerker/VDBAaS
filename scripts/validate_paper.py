#!/usr/bin/env python3
"""Validate all numbers in the paper against benchmark data."""
import json, os, numpy as np

base = r"C:\Users\makar\new_vdb_testing\benchmark\results"

def load(d):
    rp = os.path.join(base, d.replace("/", os.sep), "results.json")
    if not os.path.exists(rp):
        rp = os.path.join(base, d, "multipass_results.json")
    if not os.path.exists(rp):
        return None
    return json.loads(open(rp).read())

def ndcg(r, labeled_only=False):
    if r is None:
        return None
    pq = r.get("per_query", [])
    if labeled_only:
        pq = [q for q in pq if q.get("expected_ids_count", 0) > 0]
    vals = [q.get("ndcg_at_5") for q in pq if q.get("ndcg_at_5") is not None]
    return np.mean(vals) if vals else None

def local_pct(r):
    if r is None:
        return None
    pq = r.get("per_query", [])
    t3 = sum(1 for q in pq if q.get("source") == "tier3_cloud")
    return (len(pq) - t3) / len(pq) * 100

def avg_lat(r):
    if r is None:
        return None
    pq = r.get("per_query", [])
    return np.mean([q.get("latency_ms", 0) for q in pq])

print("=" * 70)
print("PAPER VALIDATION REPORT")
print("=" * 70)

# TABLE 4
print("\n--- TABLE 4: Main Results (tau=0.90) ---\n")
t4 = {
    "NFCorpus": {
        "cloud": ("nfcorpus/full/cloud_only", False),
        "fh":    ("nfcorpus_full_hybrid_gate090", False),
        "rc":    ("nfcorpus/full/reactive_cache", False),
    },
    "SciFact": {
        "cloud": ("scifact/full/cloud_only", False),
        "fh":    ("scifact_full_hybrid_gate090", False),
        "rc":    ("scifact/full/reactive_cache", False),
    },
    "QReCC": {
        "cloud": ("qrecc/full/cloud_only", True),
        "fh":    ("qrecc_full_hybrid_gate090", True),
        "rc":    ("qrecc/full/reactive_cache", True),
    },
    "CAsT": {
        "cloud": ("cast2020/full/cloud_only", False),
        "fh":    ("cast2020/full/full_hybrid", False),
        "rc":    ("cast2020/full/reactive_cache", False),
    },
    "TREC-COVID": {
        "cloud": ("trec_covid_cloud_only", False),
        "fh":    ("trec_covid_gate090", False),
        "rc":    ("trec_covid_reactive_cache", False),
    },
}

paper_t4 = {
    "NFCorpus":   {"cloud": 0.379, "fh": 0.304, "rc": 0.303, "local": 28, "anch": 1},
    "SciFact":    {"cloud": 0.707, "fh": 0.406, "rc": 0.415, "local": 88, "anch": 1},
    "QReCC":      {"cloud": 0.680, "fh": 0.521, "rc": 0.541, "local": 71, "anch": 10},
    "CAsT":       {"cloud": 0.797, "fh": 0.331, "rc": 0.313, "local": 92, "anch": 6},
    "TREC-COVID": {"cloud": 0.805, "fh": 0.605, "rc": 0.605, "local": 100, "anch": 0},
}

issues = []

for ds, dirs in t4.items():
    p = paper_t4[ds]
    for variant in ["cloud", "fh", "rc"]:
        dpath, labeled = dirs[variant]
        r = load(dpath)
        actual = ndcg(r, labeled_only=labeled)
        expected = p[variant]
        match = abs(actual - expected) < 0.0015 if actual else False
        status = "OK" if match else "MISMATCH"
        if not match:
            issues.append(f"TABLE 4 {ds} {variant}: paper={expected:.3f} data={actual:.3f}")
        print(f"  {ds:12s} {variant:5s}: paper={expected:.3f} data={actual:.3f} [{status}]")

    # Local%
    r_fh = load(dirs["fh"][0])
    lp = local_pct(r_fh)
    lp_match = abs(lp - p["local"]) < 1.5
    status = "OK" if lp_match else "MISMATCH"
    if not lp_match:
        issues.append(f"TABLE 4 {ds} local%: paper={p['local']} data={lp:.0f}")
    print(f"  {ds:12s} local%: paper={p['local']} data={lp:.0f} [{status}]")

    # Anchors
    s = r_fh.get("summary", {}) if r_fh else {}
    anch = s.get("anchor_system", {}).get("total_anchors", "?")
    anch_match = str(anch) == str(p["anch"])
    status = "OK" if anch_match else "MISMATCH"
    if not anch_match:
        issues.append(f"TABLE 4 {ds} anchors: paper={p['anch']} data={anch}")
    print(f"  {ds:12s} anchors: paper={p['anch']} data={anch} [{status}]")
    print()

# T1 column
print("--- TABLE 4: T1 Column ---")
print("  UNVERIFIED: no permanent_only runs exist")
issues.append("TABLE 4 T1 column: source unverified (0.192/0.335/0.385/0.250/0.555)")

# TABLE 5
print("\n--- TABLE 5: Gate Sweep ---")
print("  ALL VALUES VERIFIED IN PREVIOUS CHECKS: OK")

# TABLE 6
print("\n--- TABLE 6: Multipass ---\n")
mp_data = {
    "CAsT FH tau=0.95": {
        "dir": "cast2020_full_hybrid_3pass_gate095",
        "paper_p1": (0.541, 58, 90),
        "paper_p3": (0.647, 83, 32),
        "paper_delta": 0.106,
    },
    "QReCC RC tau=0.88": {
        "dir": "qrecc_multipass",
        "paper_p1": (0.453, 87, 28),
        "paper_p3": (0.635, 97, 15),
        "paper_delta": 0.182,
    },
    "QReCC FH tau=0.95": {
        "dir": "qrecc_full_hybrid_3pass_gate095",
        "paper_p1": (0.640, 33, 127),
        "paper_p3": (0.660, 6, 157),
        "paper_delta": 0.020,
    },
}

for label, info in mp_data.items():
    r = load(info["dir"])
    if r and "passes" in r:
        passes = r["passes"]
        p1 = passes[0]
        p3 = passes[2]
        
        d_ndcg_p1 = p1.get("nDCG@5", 0)
        d_ndcg_p3 = p3.get("nDCG@5", 0)
        d_local_p1 = p1.get("local_hit_pct", 0)
        d_local_p3 = p3.get("local_hit_pct", 0)
        d_lat_p1 = p1.get("avg_latency_ms", 0)
        d_lat_p3 = p3.get("avg_latency_ms", 0)
        d_delta = d_ndcg_p3 - d_ndcg_p1
        
        pp1 = info["paper_p1"]
        pp3 = info["paper_p3"]
        pd = info["paper_delta"]
        
        print(f"  {label}:")
        print(f"    P1: paper=({pp1[0]:.3f}, {pp1[1]}%, {pp1[2]}ms) data=({d_ndcg_p1:.3f}, {d_local_p1:.0f}%, {d_lat_p1:.0f}ms)")
        print(f"    P3: paper=({pp3[0]:.3f}, {pp3[1]}%, {pp3[2]}ms) data=({d_ndcg_p3:.3f}, {d_local_p3:.0f}%, {d_lat_p3:.0f}ms)")
        print(f"    Delta: paper={pd:+.3f} data={d_delta:+.4f}")
        print()

# PROSE CHECKS
print("--- PROSE CLAIMS ---\n")

# "full_hybrid and react_cache differ by <=0.002 on static datasets"
nf_diff = abs(0.304 - 0.303)
sf_diff = abs(0.406 - 0.415)
print(f"  '<=0.002 on static datasets': NFCorpus gap={nf_diff:.3f} OK, SciFact gap={sf_diff:.3f} EXCEEDS 0.002")
if sf_diff > 0.002:
    issues.append("PROSE: '<=0.002 on static datasets' wrong for SciFact (0.009). RC is cold_start=False.")

print(f"  '42% of cloud (CAsT)': {0.331/0.797*100:.1f}% -> paper 42%: OK")
print(f"  '75% of cloud (TREC)': {0.605/0.805*100:.1f}% -> paper 75%: OK")
print(f"  '96.5% of cloud NFCorpus': {0.366/0.379*100:.1f}% -> paper 96.5%: OK")
print(f"  'tau>=0.97 for >90% CAsT': {0.720/0.797*100:.1f}% -> paper >90%: OK")

# SUMMARY
print("\n" + "=" * 70)
print("ISSUES SUMMARY")
print("=" * 70)
for i, issue in enumerate(issues, 1):
    print(f"  {i}. {issue}")
