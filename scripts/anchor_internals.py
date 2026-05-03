"""Dump anchor system internals for discussion."""
import json
from pathlib import Path

results_path = Path(r"C:\Users\makar\new_vdb_testing\benchmark\results\qrecc\full\parallel_hybrid\results.json")
d = json.loads(results_path.read_text())
a = d["summary"]["anchor_system"]

print("=== ANCHOR SYSTEM ===")
print(f"Total anchors: {a['total_anchors']}")
print(f"Types: {a['anchor_types']}")
print(f"Avg strength: {a['avg_strength']:.2f}")
print(f"Avg radius: {a['avg_radius']}")
print(f"Prediction accuracy: {a['prediction_accuracy']:.1f}%")
print(f"Hits: {a['total_hits']}, Misses: {a['total_misses']}")

mk = a.get("markov", {})
print(f"\nMarkov transitions: {mk.get('total_transitions', 0)}")
print(f"Markov sparsity: {mk.get('sparsity', 0):.4f}")
print(f"Markov states: {mk.get('num_states', 0)}")

tm = mk.get("transition_matrix", {})
if tm:
    print(f"Transition entries: {len(tm)}")
    sorted_tm = sorted(tm.items(), key=lambda x: x[1], reverse=True)[:15]
    for (src, dst), count in sorted_tm:
        print(f"  {src} -> {dst}: {count}")

# Anchor snapshots
snapshots = d.get("anchor_snapshots", [])
if snapshots:
    print(f"\nAnchor snapshots: {len(snapshots)}")
    # Show first and last
    for label, snap in [("First", snapshots[0]), ("Last", snapshots[-1])]:
        anchors = snap.get("anchors", {})
        print(f"\n{label} snapshot: {len(anchors)} anchors")
        # Top 5 by strength
        sorted_anchors = sorted(anchors.values(), key=lambda x: x.get("strength", 0), reverse=True)[:5]
        for anc in sorted_anchors:
            print(f"  id={anc['id']}, strength={anc.get('strength',0):.0f}, radius={anc.get('radius',0):.4f}, n_queries={anc.get('n_queries',0)}")

# Per-query prediction hits
pq = d["per_query"]
pred_hits = sum(1 for q in pq if q.get("prediction_hit", False))
pred_misses = len(pq) - pred_hits
print(f"\nPrediction hits: {pred_hits}/{len(pq)} ({pred_hits/len(pq)*100:.1f}%)")

# How many queries created new anchors vs absorbed?
# Check anchor_snapshots for growth over time
if len(snapshots) > 1:
    anchor_counts = [(s.get("query_num", i), len(s.get("anchors", {}))) for i, s in enumerate(snapshots)]
    print(f"\nAnchor growth: {anchor_counts[0][1]} -> {anchor_counts[-1][1]}")
    # Show growth at quartiles
    q1 = len(snapshots) // 4
    q2 = len(snapshots) // 2
    q3 = 3 * len(snapshots) // 4
    for label, idx in [("25%", q1), ("50%", q2), ("75%", q3)]:
        if idx < len(snapshots):
            print(f"  At {label} ({snapshots[idx].get('query_num', idx)}): {len(snapshots[idx].get('anchors', {}))} anchors")