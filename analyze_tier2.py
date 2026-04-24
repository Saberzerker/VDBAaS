"""Analyze Phase 5.7+ (threshold=0.90) Tier 2 and anchor system."""
import json
import pandas as pd
import numpy as np

df = pd.read_csv('benchmark/results/nfcorpus/full/parallel_hybrid/results.csv')
with open('benchmark/results/nfcorpus/full/parallel_hybrid/results.json') as f:
    results = json.load(f)

ndcg_col = 'ndcg_at_5' if 'ndcg_at_5' in df.columns else 'ndcg_at_k'

print("=" * 70)
print("1. TIER 2 FILL RATE OVER TIME")
print("=" * 70)

# Cache snapshots from benchmark
if 'cache_snapshots' in results:
    print("\nCache snapshots (sampled):")
    print(f"{'Q':>4s} {'size':>5s} {'cap':>5s} {'fill%':>6s} {'avg_wt':>6s} {'reactive':>8s} {'predictive':>10s}")
    for snap in results['cache_snapshots']:
        print(f"Q{snap['query_num']:3d}  {snap['current_size']:4d}/{snap['capacity']:4d}  {snap['fill_rate']:5.1f}%  {snap['avg_weight']:5.2f}  {snap.get('reactive_count',0):7d}  {snap.get('predictive_count',0):9d}")

# Per-query dynamic fill rate
print("\nDynamic fill rate by phase:")
for phase in ['cold', 'warmup', 'steady']:
    sub = df[df['calibration_phase'] == phase]
    if 'dynamic_fill_rate_after' in sub.columns:
        fill = sub['dynamic_fill_rate_after'].dropna()
        if len(fill) > 0:
            print(f"  {phase:8s}: mean={fill.mean():.1%}  min={fill.min():.1%}  max={fill.max():.1%}  n={len(fill)}")

# Admission source breakdown
print()
print("=" * 70)
print("2. TIER 2 ADMISSION SOURCES")
print("=" * 70)

# From final state
final_cache = results['cache_snapshots'][-1] if results.get('cache_snapshots') else {}
print(f"\nFinal Tier 2 state:")
print(f"  Size: {final_cache.get('current_size', '?')}/{final_cache.get('capacity', '?')}")
print(f"  Fill rate: {final_cache.get('fill_rate', 0):.1f}%")
print(f"  Avg weight: {final_cache.get('avg_weight', 0):.2f}")

# Reactive vs predictive admissions (from metadata stats)
s = results['summary']
print(f"\nTotal admissions:")
print(f"  Admitted: {s.get('dynamic_admissions_total', 0)}")
print(f"  Evicted:  {s.get('dynamic_evictions_total', 0)}")
print(f"  Net gain: {s.get('dynamic_admissions_total', 0) - s.get('dynamic_evictions_total', 0)}")
print(f"  Skips (duplicate): {s.get('dynamic_duplicate_skips_total', 0)}")
print(f"  Skips (ID match): {s.get('dynamic_id_skips_total', 0)}")
print(f"  Skips (Tier 1):   {s.get('dynamic_tier1_skips_total', 0)}")
print(f"  Skips (neighbor): {s.get('dynamic_neighborhood_skips_total', 0)}")

# Source breakdown from metadata if available
if final_cache.get('reactive_count') is not None or final_cache.get('predictive_count') is not None:
    reactive = final_cache.get('reactive_count', 0)
    predictive = final_cache.get('predictive_count', 0)
    total = reactive + predictive
    print(f"\n  Reactive (cloud->T2): {reactive} ({reactive/max(total,1)*100:.1f}%)")
    print(f"  Predictive (prefetch): {predictive} ({predictive/max(total,1)*100:.1f}%)")
    print(f"  Total source-tagged:   {total}")

# Per-query admission breakdown
if 'cache_admitted_count' in df.columns:
    total_admitted = df['cache_admitted_count'].sum()
    # By source
    for src in ['tier3_cloud', 'tier1_permanent', 'tier2_dynamic']:
        sub = df[df['source'] == src]
        admitted = sub['cache_admitted_count'].sum()
        print(f"  Queries from {src}: admitted {admitted} across {len(sub)} queries")

print()
print("=" * 70)
print("3. ANCHOR SYSTEM")
print("=" * 70)

if 'anchor_snapshots' in results and len(results['anchor_snapshots']) > 0:
    print("\nAnchor snapshots (sampled):")
    print(f"{'Q':>4s} {'total':>6s} {'weak':>5s} {'medium':>6s} {'strong':>7s} {'perm':>5s} {'preds':>6s} {'accuracy':>9s}")
    for snap in results['anchor_snapshots']:
        types = snap.get('anchor_types', {})
        print(f"Q{snap['query_num']:3d}  {snap['total_anchors']:5d}  {types.get('weak',0):4d}  {types.get('medium',0):5d}  {types.get('strong',0):6d}  {types.get('permanent',0):4d}  {snap.get('active_predictions',0):5d}  {snap.get('prediction_accuracy',0):8.1f}%")
    
    final = results['anchor_snapshots'][-1]
    types = final.get('anchor_types', {})
    print(f"\nFinal anchor state:")
    print(f"  Total: {final['total_anchors']}")
    print(f"  Weak: {types.get('weak',0)}")
    print(f"  Medium: {types.get('medium',0)}")
    print(f"  Strong: {types.get('strong',0)}")
    print(f"  Permanent: {types.get('permanent',0)}")
    print(f"  Active predictions: {final.get('active_predictions',0)}")
    print(f"  Prediction accuracy: {final.get('prediction_accuracy',0):.1f}%")

# Prediction metrics from summary
print(f"\nPrediction metrics:")
print(f"  Accuracy (geometric): {s.get('prediction_accuracy_pct',0):.1f}%")
print(f"  Tier 2 hit rate: {s.get('tier2_hit_rate_pct',0):.1f}%")
print(f"  Prediction yield: {s.get('prediction_yield_pct',0):.1f}%")

# Correlation: prediction hits vs nDCG
if 'prediction_hit' in df.columns and ndcg_col:
    pred_hit = df[df['prediction_hit'] == True]
    pred_miss = df[df['prediction_hit'] == False]
    if len(pred_hit) > 0 and len(pred_miss) > 0:
        print(f"\nPrediction hit vs quality:")
        print(f"  Hit  (n={len(pred_hit)}): nDCG={pred_hit[ndcg_col].mean():.3f}")
        print(f"  Miss (n={len(pred_miss)}): nDCG={pred_miss[ndcg_col].mean():.3f}")

print()
print("=" * 70)
print("4. QUALITY BY SERVE SOURCE")
print("=" * 70)

if ndcg_col:
    for src in ['tier3_cloud', 'tier1_permanent', 'tier2_dynamic']:
        sub = df[df['source'] == src]
        if len(sub) > 0 and ndcg_col in sub:
            vals = sub[ndcg_col].dropna()
            if len(vals) > 0:
                print(f"  {src:18s}: nDCG={vals.mean():.3f}  median={vals.median():.3f}  n={len(sub)} ({len(sub)/len(df)*100:.1f}%)")

print()
print("=" * 70)
print("5. LOCAL vs CLOUD nDCG BY PHASE")
print("=" * 70)

if ndcg_col:
    for phase in ['cold', 'warmup', 'steady']:
        sub = df[df['calibration_phase'] == phase]
        if len(sub) == 0:
            continue
        local = sub[sub['source'].isin(['tier1_permanent', 'tier2_dynamic'])]
        cloud = sub[sub['source'] == 'tier3_cloud']
        loc_ndcg = local[ndcg_col].mean() if len(local) > 0 and ndcg_col in local else 0
        cld_ndcg = cloud[ndcg_col].mean() if len(cloud) > 0 and ndcg_col in cloud else 0
        print(f"  {phase:8s}: local nDCG={loc_ndcg:.3f} (n={len(local)})  cloud nDCG={cld_ndcg:.3f} (n={len(cloud)})  total={len(sub)}")

print()
print("=" * 70)
print("6. TIER 2 QUALITY EVOLUTION")
print("=" * 70)

if ndcg_col and 'dynamic_fill_rate_after' in df.columns:
    # Split into quartiles by query order
    df_sorted = df.reset_index(drop=True)
    df_sorted['order'] = range(len(df_sorted))
    q1_end = len(df_sorted) // 4
    q2_end = len(df_sorted) // 2
    q3_end = 3 * len(df_sorted) // 4
    
    for label, start, end in [('Q1 (1-25%)', 0, q1_end), ('Q2 (25-50%)', q1_end, q2_end), 
                               ('Q3 (50-75%)', q2_end, q3_end), ('Q4 (75-100%)', q3_end, len(df_sorted))]:
        sub = df_sorted.iloc[start:end]
        local_sub = sub[sub['source'].isin(['tier1_permanent', 'tier2_dynamic'])]
        cloud_sub = sub[sub['source'] == 'tier3_cloud']
        loc_ndcg = local_sub[ndcg_col].mean() if len(local_sub) > 0 else 0
        cld_ndcg = cloud_sub[ndcg_col].mean() if len(cloud_sub) > 0 else 0
        fill = sub['dynamic_fill_rate_after'].mean() if 'dynamic_fill_rate_after' in sub else 0
        local_pct = len(local_sub) / max(len(sub), 1) * 100
        print(f"  {label}: local={local_pct:.0f}% (nDCG={loc_ndcg:.3f})  cloud={100-local_pct:.0f}% (nDCG={cld_ndcg:.3f})  fill={fill:.0%}")
