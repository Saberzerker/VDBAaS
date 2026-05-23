"""Analyze Phase 5.7 results to validate diagnosis."""
import json
import pandas as pd
import numpy as np

df = pd.read_csv('benchmark/results/nfcorpus/full/parallel_hybrid/results.csv')

ndcg_col = 'ndcg_at_5' if 'ndcg_at_5' in df.columns else 'ndcg_at_k' if 'ndcg_at_k' in df.columns else None

# 1. Per-query nDCG over time
print("=" * 70)
print("1. PER-QUERY nDCG OVER TIME")
print("=" * 70)

if ndcg_col:
    for phase in ['cold', 'warmup', 'steady']:
        sub = df[df['calibration_phase'] == phase]
        vals = sub[ndcg_col].dropna()
        if len(vals) > 0:
            print(f"  {phase:8s}: nDCG mean={vals.mean():.3f}  median={vals.median():.3f}  n={len(vals)}")
    
    # Rolling average
    df2 = df.reset_index(drop=True)
    df2['ndcg_rolling'] = df2[ndcg_col].rolling(20, min_periods=1).mean()
    
    print("\nSampled per-query:")
    for idx in [0, 4, 9, 19, 49, 99, 149, 199, 249, 299, 322]:
        if idx < len(df2):
            r = df2.iloc[idx]
            ndcg_v = r[ndcg_col]
            roll_v = r['ndcg_rolling']
            sig = r.get('gate_signal', np.nan)
            thr = r.get('gate_threshold', np.nan)
            cos = r.get('gate_best_cosine', np.nan)
            bm25r = r.get('gate_best_bm25_raw', np.nan)
            bm25n = r.get('gate_best_bm25_norm', np.nan)
            phase = r.get('calibration_phase', '?')
            src = r.get('source', '?')
            print(f"  Q{idx+1:3d} nDCG={ndcg_v:6.3f} roll={roll_v:6.3f} phase={phase:6s} sig={sig:6.3f} thr={thr:5.3f} cos={cos:6.3f} bm25={bm25r:6.1f}/{bm25n:.3f} src={src}")

# 2. BM25 contribution
print()
print("=" * 70)
print("2. BM25 CONTRIBUTION TO GATE SIGNAL")
print("=" * 70)

valid = df[df['gate_signal'].notna()].copy()
print(f"\nGate signal decomposition (n={len(valid)}):")
print(f"  gate_signal:     mean={valid['gate_signal'].mean():.3f}  std={valid['gate_signal'].std():.3f}  min={valid['gate_signal'].min():.3f}  max={valid['gate_signal'].max():.3f}")
print(f"  cosine (best):   mean={valid['gate_best_cosine'].mean():.3f}  std={valid['gate_best_cosine'].std():.3f}")
print(f"  bm25_raw:        mean={valid['gate_best_bm25_raw'].mean():.1f}   std={valid['gate_best_bm25_raw'].std():.1f}")
print(f"  bm25_norm:       mean={valid['gate_best_bm25_norm'].mean():.3f}  std={valid['gate_best_bm25_norm'].std():.3f}")

# BM25 vs cosine-only decision
alpha = 0.7
valid['cosine_only'] = valid['gate_best_cosine']
valid['dec_with_bm25'] = valid['gate_signal'] >= valid['gate_threshold']
valid['dec_cosine_only'] = valid['cosine_only'] >= valid['gate_threshold']
valid['bm25_changed'] = valid['dec_with_bm25'] != valid['dec_cosine_only']

changed = valid['bm25_changed'].sum()
bm25_approved = valid[(valid['dec_with_bm25']) & (~valid['dec_cosine_only'])]
bm25_rejected = valid[(~valid['dec_with_bm25']) & (valid['dec_cosine_only'])]

print(f"\nBM25 decision impact:")
print(f"  Total: {len(valid)}")
print(f"  BM25 changed decision: {changed} ({changed/len(valid)*100:.1f}%)")
print(f"  BM25 approved (cosine failed, BM25 pushed over): {len(bm25_approved)}")
print(f"  BM25 rejected (cosine passed, BM25 blocked):     {len(bm25_rejected)}")

if len(bm25_approved) > 0:
    print(f"\n  BM25 false positives (n={len(bm25_approved)}):")
    print(f"    cosine was: {bm25_approved['gate_best_cosine'].mean():.3f} mean (below threshold)")
    print(f"    BM25 pushed to: {bm25_approved['gate_signal'].mean():.3f} mean (above threshold)")

# 3. BM25 vs relevance
print()
print("=" * 70)
print("3. BM25 vs RELEVANCE CORRELATION")
print("=" * 70)

if ndcg_col and len(valid) > 0:
    good = valid[valid[ndcg_col] > 0.5]
    bad = valid[valid[ndcg_col] == 0]
    mid = valid[(valid[ndcg_col] > 0) & (valid[ndcg_col] <= 0.5)]
    
    print(f"\nBM25 by result quality:")
    if len(good) > 0:
        print(f"  Good (nDCG>0.5, n={len(good)}): bm25_raw={good['gate_best_bm25_raw'].mean():.1f}  bm25_norm={good['gate_best_bm25_norm'].mean():.3f}  cosine={good['gate_best_cosine'].mean():.3f}")
    if len(mid) > 0:
        print(f"  Mid  (0<nDCG<=0.5, n={len(mid)}): bm25_raw={mid['gate_best_bm25_raw'].mean():.1f}  bm25_norm={mid['gate_best_bm25_norm'].mean():.3f}  cosine={mid['gate_best_cosine'].mean():.3f}")
    if len(bad) > 0:
        print(f"  Bad  (nDCG=0, n={len(bad)}):     bm25_raw={bad['gate_best_bm25_raw'].mean():.1f}  bm25_norm={bad['gate_best_bm25_norm'].mean():.3f}  cosine={bad['gate_best_cosine'].mean():.3f}")
    
    if len(good) > 0 and len(bad) > 0:
        from scipy import stats
        t1, p1 = stats.ttest_ind(good['gate_best_bm25_raw'], bad['gate_best_bm25_raw'])
        t2, p2 = stats.ttest_ind(good['gate_best_cosine'], bad['gate_best_cosine'])
        print(f"\n  BM25 discriminability: t={t1:.2f} p={p1:.4f} {'SIGNIFICANT' if p1 < 0.05 else 'NOT sig'}")
        print(f"  Cosine discriminability: t={t2:.2f} p={p2:.4f} {'SIGNIFICANT' if p2 < 0.05 else 'NOT sig'}")

# 4. Key question: what threshold would give cloud-quality nDCG?
print()
print("=" * 70)
print("4. THRESHOLD CALIBRATION ANALYSIS")
print("=" * 70)

if ndcg_col:
    # Sort by gate signal descending
    sorted_df = valid.sort_values('gate_signal', ascending=False).reset_index(drop=True)
    
    print("\nIf we set threshold at different percentiles of gate signal:")
    for pct in [50, 70, 75, 80, 85, 90, 95]:
        threshold = np.percentile(sorted_df['gate_signal'], pct)
        above = sorted_df[sorted_df['gate_signal'] >= threshold]
        below = sorted_df[sorted_df['gate_signal'] < threshold]
        n_served = len(above)
        n_cloud = len(below)
        if len(above) > 0:
            ndcg_local = above[ndcg_col].mean()
        else:
            ndcg_local = 0
        if len(below) > 0:
            ndcg_cloud = below[ndcg_col].mean()
        else:
            ndcg_cloud = 0
        weighted = (n_served * ndcg_local + n_cloud * ndcg_cloud) / max(len(sorted_df), 1)
        print(f"  P{pct}: thresh={threshold:.3f}  local={n_served:3d} (nDCG={ndcg_local:.3f})  cloud={n_cloud:3d} (nDCG={ndcg_cloud:.3f})  weighted={weighted:.3f}")
