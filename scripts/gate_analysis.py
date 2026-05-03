"""Analyze gate behavior and quality by source tier."""
import json
import numpy as np
from pathlib import Path
from collections import Counter

results_path = Path(r"C:\Users\makar\new_vdb_testing\benchmark\results\qrecc\full\parallel_hybrid\results.json")
d = json.loads(results_path.read_text())
pq = d["per_query"]
total = len(pq)

# Gate stats
gs = np.array([q["gate_signal"] for q in pq])
gt = np.array([q["gate_threshold"] for q in pq])
gc = np.array([q["gate_best_cosine"] for q in pq])

print("=== GATE STATS ===")
print(f"Gate signal: mean={gs.mean():.4f}, P25={np.percentile(gs,25):.4f}, P50={np.percentile(gs,50):.4f}, P75={np.percentile(gs,75):.4f}")
print(f"Gate threshold: mean={gt.mean():.4f}, P25={np.percentile(gt,25):.4f}, P50={np.percentile(gt,50):.4f}, P75={np.percentile(gt,75):.4f}")
print(f"Best cosine: mean={gc.mean():.4f}, P25={np.percentile(gc,25):.4f}, P50={np.percentile(gc,50):.4f}, P75={np.percentile(gc,75):.4f}")

# Source distribution
sources = Counter(q["source"] for q in pq)
t1n = sources.get("tier1_permanent", 0)
t2n = sources.get("tier2_dynamic", 0)
t3n = sources.get("tier3_cloud", 0)
print(f"\nSource: T1={t1n} ({t1n/total*100:.1f}%), T2={t2n} ({t2n/total*100:.1f}%), T3={t3n} ({t3n/total*100:.1f}%)")

# Quality by source
for src in ["tier1_permanent", "tier2_dynamic", "tier3_cloud"]:
    qs = [q for q in pq if q["source"] == src]
    if qs:
        conf = np.mean([q["confidence"] for q in qs])
        sim = np.mean([q["best_local_similarity"] for q in qs])
        print(f"  {src}: n={len(qs)}, confidence={conf:.4f}, similarity={sim:.4f}")

# Gate threshold over time
for label, start, end in [("First 50", 0, 50), ("Middle 50", total//2-25, total//2+25), ("Last 50", total-50, total)]:
    t = gt[start:end]
    print(f"Threshold {label}: mean={t.mean():.4f}")

# What if we raised the gate threshold?
# Simulate: for each query, if gate_signal < new_threshold, it would go to cloud
print("\n=== GATE THRESHOLD SWEEP ===")
print("Threshold | Local% | T2%   | T3%   | Avg_conf | Avg_sim")
print("-" * 65)
for thresh in [0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98]:
    local = [q for q in pq if q["gate_signal"] >= thresh]
    cloud = [q for q in pq if q["gate_signal"] < thresh]
    local_pct = len(local) / total * 100
    cloud_pct = len(cloud) / total * 100
    if local:
        avg_conf = np.mean([q["confidence"] for q in local])
        avg_sim = np.mean([q["best_local_similarity"] for q in local])
    else:
        avg_conf = 0
        avg_sim = 0
    print(f"  {thresh:.2f}    | {local_pct:5.1f}% |       | {cloud_pct:5.1f}% | {avg_conf:.4f}   | {avg_sim:.4f}")

# Cloud baseline for comparison
cloud_path = Path(r"C:\Users\makar\new_vdb_testing\benchmark\results\qrecc\full\cloud_only\results.json")
if cloud_path.exists():
    cd = json.loads(cloud_path.read_text())
    cpq = cd["per_query"]
    print(f"\nCloud baseline: n={len(cpq)}, avg_conf={np.mean([q['confidence'] for q in cpq]):.4f}")