#!/usr/bin/env python3
"""Quick comparison of multipass results."""
import json, sys
from pathlib import Path

results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("benchmark/results/consensus_fixes")

for d in sorted(results_dir.iterdir()):
    rfile = d / "multipass_results.json"
    if not rfile.exists():
        continue
    data = json.load(open(rfile))
    variant = data["config"]["variant"]
    print(f"=== {d.name} ({variant}) ===")
    for p in data["passes"]:
        pid = p["pass"]
        ndcg = p["nDCG@5"]
        rec = p["Recall@5"]
        lh = p["local_hit_pct"]
        t2 = p["tier2_pct"]
        t3 = p["tier3_pct"]
        anc = p["anchors_total"]
        cs = p["cache_size"]
        print(f"  P{pid}: nDCG={ndcg:.4f} Recall={rec:.4f} local={lh:.1f}% T2={t2:.1f}% T3={t3:.1f}% anchors={anc} cache={cs}")
    delta = data["delta"]["ndcg_improvement"]
    print(f"  delta_nDCG: {delta:.4f}")
    print()

# Also check true_lru baseline
baseline_dir = Path("benchmark/results/baselines")
if baseline_dir.exists():
    for jf in sorted(baseline_dir.rglob("results.json")):
        b = json.load(open(jf))
        print(f"=== BASELINE: {jf.parent.parent.name}/{jf.parent.name} ===")
        print(f"  nDCG@5={b.get('mean_ndcg_at_k', b.get('nDCG@5', '?'))}")
        print(f"  Recall@5={b.get('mean_recall_at_k', b.get('Recall@5', '?'))}")