"""Print detailed sweep results for all corpora."""
import json
from pathlib import Path

RESULTS = Path("benchmark/results/full_sweep_v2")

# NFCorpus
print("=== NFCorpus ===")
with open(RESULTS / "nfcorpus" / "sweep_summary.json") as f:
    nf = json.load(f)
print(f"Best: {nf['best_config']} nDCG={nf['best_ndcg']:.4f}")
for t1_key, gates in nf["all_results"].items():
    for gate, r in sorted(gates.items(), key=lambda x: float(x[0])):
        a = r.get("anchor_stats", {})
        types = a.get("anchor_types", {})
        print(f"  {t1_key} G={float(gate):.2f}: nDCG={r['ndcg']:.4f} MRR={r['mrr']:.4f} lat={r['latency']:.0f}ms "
              f"local={r['local_pct']:.1f}% T1={r['t1_hit_pct']:.1f}% T2={r['t2_hit_pct']:.1f}% "
              f"anchors={a.get('total_anchors',0)} w={types.get('weak',0)} m={types.get('medium',0)} s={types.get('strong',0)} "
              f"pred_acc={r['prediction_accuracy']:.1f}% "
              f"eps={a.get('epsilon',0):.4f} mr={a.get('max_radius',0):.4f} pt={a.get('prediction_threshold',0):.4f}")

# SciFact
print("\n=== SciFact ===")
with open(RESULTS / "scifact" / "sweep_summary.json") as f:
    sf = json.load(f)
print(f"Best: {sf['best_config']} nDCG={sf['best_ndcg']:.4f}")
for t1_key, gates in sf["all_results"].items():
    for gate, r in sorted(gates.items(), key=lambda x: float(x[0])):
        a = r.get("anchor_stats", {})
        types = a.get("anchor_types", {})
        print(f"  {t1_key} G={float(gate):.2f}: nDCG={r['ndcg']:.4f} MRR={r['mrr']:.4f} lat={r['latency']:.0f}ms "
              f"local={r['local_pct']:.1f}% T1={r['t1_hit_pct']:.1f}% T2={r['t2_hit_pct']:.1f}% "
              f"anchors={a.get('total_anchors',0)} pred_acc={r['prediction_accuracy']:.1f}%")

# TREC-COVID
print("\n=== TREC-COVID ===")
with open(RESULTS / "trec-covid" / "gate_sweep_summary.json") as f:
    tc = json.load(f)
print(f"Best: gate={tc['best_gate']:.2f} nDCG={tc['best_ndcg']:.4f}")
for gate_key, r in tc["all_results"].items():
    a = r.get("anchor_stats", {})
    types = a.get("anchor_types", {})
    print(f"  {gate_key}: nDCG={r['ndcg']:.4f} MRR={r['mrr']:.4f} lat={r['latency']:.0f}ms "
          f"local={r['local_pct']:.1f}% T1={r['t1_hit_pct']:.1f}% T2={r['t2_hit_pct']:.1f}% "
          f"anchors={a.get('total_anchors',0)} pred_acc={r['prediction_accuracy']:.1f}% "
          f"eps={a.get('epsilon',0):.4f} mr={a.get('max_radius',0):.4f} pt={a.get('prediction_threshold',0):.4f}")

# Cloud baselines
print("\n=== Cloud-Only Baselines ===")
for corpus in ["nfcorpus", "scifact", "trec-covid"]:
    p = Path(f"benchmark/results/{corpus}/full/cloud_only/results.json")
    if p.exists():
        with open(p) as f:
            d = json.load(f)
        s = d.get("summary", {})
        print(f"  {corpus}: nDCG={s.get('mean_ndcg_at_k',0):.4f} MRR={s.get('mean_mrr_at_k',0):.4f} lat={s.get('avg_latency',0):.0f}ms")
