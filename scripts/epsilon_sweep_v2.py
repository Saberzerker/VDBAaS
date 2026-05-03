#!/usr/bin/env python
"""Sweep epsilon × max_radius × max_absorption for NFCorpus.
The mega-anchor problem: one anchor absorbs 60-90% of queries.
Fix: cap absorption per anchor (max_absorption).
"""
import sys, json
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.benchmark import HybridVDBBenchmark

manifest = str(PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus" / "queries_manifest.jsonl")
bench = HybridVDBBenchmark(
    test_mode="full", manifest_file=manifest, top_k=5,
    variant="parallel_hybrid", collection_name="hybrid_vdb_beir_nfcorpus",
)
bench.initialize_vdb_system()
qids, qtexts, qembs, qtypes, eids, qmeta = bench.get_queries()

Q = np.array(qembs, dtype="float32")
norms = np.linalg.norm(Q, axis=1, keepdims=True)
Q = Q / np.maximum(norms, 1e-10)
n = Q.shape[0]
print(f"Queries: {n}, dim: {Q.shape[1]}")
bench.router.shutdown()

def simulate_absorption(queries, epsilon, max_radius, max_absorption=None, prediction_threshold=0.70):
    """Simulate anchor absorption with closest-match + absorption cap."""
    anchors = []  # (centroid, count, radius, query_ids, frozen)
    
    for i, q in enumerate(queries):
        best_id = None
        best_dist = float('inf')
        
        for idx, (centroid, count, radius, qids, frozen) in enumerate(anchors):
            if frozen:
                continue  # Cap reached, don't absorb into this anchor
            dist = 1.0 - np.dot(q, centroid)
            effective_threshold = min(radius + epsilon, max_radius)
            if dist <= effective_threshold and dist < best_dist:
                best_dist = dist
                best_id = idx
        
        if best_id is not None:
            centroid, count, radius, qids, frozen = anchors[best_id]
            new_count = count + 1
            new_centroid = (count / new_count) * centroid + (1.0 / new_count) * q
            norm = np.linalg.norm(new_centroid)
            if norm > 0:
                new_centroid = new_centroid / norm
            new_radius = min(max(radius, best_dist), max_radius)
            new_frozen = (max_absorption is not None and new_count >= max_absorption)
            anchors[best_id] = (new_centroid, new_count, new_radius, qids + [i], new_frozen)
        else:
            anchors.append((q.copy(), 1, 0.0, [i], False))
    
    counts = [a[1] for a in anchors]
    radii = [a[2] for a in anchors]
    markov_feasible = sum(1 for c in counts if c >= 5)
    total_transitions = sum(c - 1 for c in counts if c >= 5)
    
    # Prediction accuracy: centroid sim to next query in basin
    pred_matches = 0
    pred_attempts = 0
    for a in anchors:
        qids = a[3]
        centroid = a[0]
        for j in range(len(qids) - 1):
            pred_attempts += 1
            next_q = queries[qids[j + 1]]
            sim = np.dot(centroid, next_q)
            if sim >= prediction_threshold:
                pred_matches += 1
    pred_acc = pred_matches / max(pred_attempts, 1)
    
    return {
        "n_anchors": len(anchors),
        "counts": counts,
        "radii": radii,
        "markov_feasible": markov_feasible,
        "total_transitions": total_transitions,
        "pred_accuracy": pred_acc,
        "avg_basin_size": float(np.mean(counts)),
        "max_basin_size": int(np.max(counts)),
        "median_basin_size": float(np.median(counts)),
        "avg_radius": float(np.mean(radii)),
        "median_radius": float(np.median(radii)),
    }

# Targeted sweep: epsilon × max_radius × max_absorption
epsilons = [0.08, 0.10, 0.12, 0.15]
max_radii = [0.12, 0.15, 0.18, 0.20]
max_absorptions = [None, 10, 15, 20, 30]

print(f"\n{'='*130}")
print(f"SWEEP: epsilon x max_radius x max_absorption (closest-match, prediction_threshold=0.70)")
print(f"{'='*130}")
print(f"{'eps':>6} {'max_r':>6} {'max_abs':>7} {'anc':>5} {'avg_bs':>7} {'med_bs':>7} {'max_bs':>7} {'mk_feas':>7} {'trans':>6} {'avg_rad':>8} {'pred_acc':>8} {'verdict':>10}")
print("-" * 130)

sweet_spots = []
for eps in epsilons:
    for max_r in max_radii:
        for max_abs in max_absorptions:
            r = simulate_absorption(Q, eps, max_r, max_abs)
            n_anc = r["n_anchors"]
            mk = r["markov_feasible"]
            max_bs = r["max_basin_size"]
            
            if 20 <= n_anc <= 50 and mk >= 15 and max_bs < 50:
                verdict = "SWEET"
            elif 15 <= n_anc <= 60 and mk >= 10 and max_bs < 80:
                verdict = "~near"
            elif n_anc < 15:
                verdict = "too few"
            elif n_anc > 60:
                verdict = "too many"
            else:
                verdict = "?"
            
            abs_str = str(max_abs) if max_abs else "none"
            print(f"{eps:>6.3f} {max_r:>6.2f} {abs_str:>7} {n_anc:>5d} {r['avg_basin_size']:>7.1f} {r['median_basin_size']:>7.0f} {max_bs:>7d} {mk:>7d} {r['total_transitions']:>6d} {r['avg_radius']:>8.4f} {r['pred_accuracy']:>8.1%} {verdict:>10}")
            
            if 20 <= n_anc <= 50 and mk >= 15 and max_bs < 50:
                sweet_spots.append({"epsilon": eps, "max_radius": max_r, "max_absorption": max_abs, **r})

if sweet_spots:
    print(f"\n{'='*100}")
    print("SWEET SPOT CANDIDATES (20-50 anchors, >=15 Markov-feasible, max_basin < 50):")
    print(f"{'='*100}")
    sweet_spots.sort(key=lambda r: (-r["markov_feasible"], -r["pred_accuracy"], abs(r["n_anchors"] - 30)))
    for r in sweet_spots[:10]:
        print(f"  eps={r['epsilon']:.3f} max_r={r['max_radius']:.2f} max_abs={r['max_absorption']}: "
              f"{r['n_anchors']} anchors, avg={r['avg_basin_size']:.1f}, max={r['max_basin_size']}, "
              f"mk_feas={r['markov_feasible']}, trans={r['total_transitions']}, "
              f"avg_rad={r['avg_radius']:.4f}, pred_acc={r['pred_accuracy']:.1%}")
else:
    print("\nNo sweet spot candidates. Best near-misses:")
    near = []
    for eps in epsilons:
        for max_r in max_radii:
            for max_abs in max_absorptions:
                r = simulate_absorption(Q, eps, max_r, max_abs)
                n_anc = r["n_anchors"]
                mk = r["markov_feasible"]
                max_bs = r["max_basin_size"]
                if 15 <= n_anc <= 60 and mk >= 5:
                    near.append({"epsilon": eps, "max_radius": max_r, "max_absorption": max_abs, **r})
    near.sort(key=lambda r: (-r["markov_feasible"], -r["pred_accuracy"]))
    for r in near[:15]:
        abs_str = str(r['max_absorption']) if r['max_absorption'] else 'none'
        print(f"  eps={r['epsilon']:.3f} max_r={r['max_radius']:.2f} max_abs={abs_str}: "
              f"{r['n_anchors']} anc, avg={r['avg_basin_size']:.1f}, max={r['max_basin_size']}, "
              f"mk={r['markov_feasible']}, trans={r['total_transitions']}, "
              f"rad={r['avg_radius']:.4f}, pred={r['pred_accuracy']:.1%}")

# Save
out_path = PROJECT_ROOT / "benchmark" / "results" / "epsilon_sweep_v2.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
for r in sweet_spots:
    for k, v in r.items():
        if isinstance(v, (np.integer, np.floating)):
            r[k] = float(v)
with open(out_path, "w") as f:
    json.dump(sweet_spots, f, indent=2, default=str)
print(f"\n[SAVE] {out_path}")