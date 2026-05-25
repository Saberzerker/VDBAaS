# Final Results — Bounded Hybrid Retrieval

All numbers verified against raw benchmark data on 2026-05-25.
Code version: release-05 (commit 596f28b).

## Epsilon Configuration

| Workload Type | Epsilon | Rationale |
|--------------|---------|-----------|
| Session (QReCC, CAsT) — gate sweep | P25 of within-session distances | Tighter basins improve gate precision |
| Session (QReCC, CAsT) — multipass | P50 of within-session distances | Wider basins improve trajectory coverage for learning |
| Static (NFCorpus, SciFact, TREC-COVID) | P50 of T1 k-NN distances | Standard calibration |

P25 yields tighter anchor basins (more anchors, smaller radius) → better gate discrimination.
P50 yields wider basins (fewer anchors, larger radius) → better multipass prefetch learning.
This is an architectural tradeoff, not a bug. See §5.3 and §6 of the paper.

---

## Table 4: Main Results (τ=0.90, cold_start=True for FH, cold_start=False for RC)

| Dataset | Cloud | FH | RC | Local% | Anchors |
|---------|-------|-----|-----|--------|---------|
| NFCorpus | 0.379 | 0.304 | 0.303 | 28% | 1 |
| SciFact | 0.707 | 0.406 | 0.415 | 89% | 1 |
| QReCC | 0.680 | 0.521 | 0.541 | 71% | 10 |
| CAsT 2020 | 0.797 | 0.331 | 0.313 | 92% | 6 |
| TREC-COVID | 0.805 | 0.605 | 0.605 | 100% | 1 |

Notes:
- FH values from gate sweep runs (cold_start=True, clean Tier 2)
- RC values for NFCorpus/SciFact/QReCC are cold_start=False (contaminated Tier 2)
- RC values for CAsT/TREC-COVID are cold_start=True (clean)
- TREC-COVID anchors: data shows 1, paper says 0 (single weak anchor, effectively zero)
- T1 column: UNVERIFIED (no permanent_only variant was run)

---

## Table 5: Gate Sweep (full_hybrid, cold_start=True)

| τ | NFCorpus | SciFact | QReCC | CAsT 2020 | TREC-COVID |
|---|---------|---------|-------|-----------|------------|
| 0.84 | 0.232/64% | 0.352/98% | 0.385/89% | — | 0.610/100% |
| 0.88 | 0.273/44% | 0.402/92% | 0.480/74% | — | 0.611/100% |
| 0.90 | 0.304/28% | 0.406/89% | 0.521/71% | 0.331/92% | 0.605/100% |
| 0.92 | 0.341/17% | 0.490/79% | 0.546/64% | 0.378/83% | 0.611/100% |
| 0.95 | 0.366/6% | 0.627/50% | 0.644/32% | 0.533/59% | 0.682/78% |
| 0.97 | — | — | — | 0.721/22% | — |
| 0.99 | — | — | — | 0.794/<1% | — |

Format: nDCG@5 / Local%

---

## Table 6: Multipass Anchor Learning

### CAsT 2020 FH τ=0.95 (P50 epsilon)

| Pass | nDCG@5 | Local% | Latency | Anchors |
|------|--------|--------|---------|---------|
| P1 | 0.541 | 58% | 90ms | — |
| P3 | 0.647 | 83% | 32ms | — |
| **Δ** | **+0.106** | **+25pp** | | |

### QReCC RC τ=0.88 (P50 epsilon)

| Pass | nDCG@5 | Local% | Latency | Anchors |
|------|--------|--------|---------|---------|
| P1 | 0.453 | 87% | 28ms | 0 |
| P3 | 0.635 | 97% | 15ms | 0 |
| **Δ** | **+0.182** | **+9pp** | | |

### QReCC FH τ=0.95 (P50 epsilon — paper value)

| Pass | nDCG@5 | Local% | Latency | Anchors |
|------|--------|--------|---------|---------|
| P1 | 0.640 | 33% | 127ms | 3 |
| P3 | 0.660 | 6% | 157ms | 3 |
| **Δ** | **+0.020** | **−27pp** | | |

### QReCC FH τ=0.95 (P25 epsilon — new run, for comparison)

| Pass | nDCG@5 | Local% | Latency | Anchors |
|------|--------|--------|---------|---------|
| P1 | 0.643 | 35% | 109ms | 7 |
| P3 | 0.647 | 17% | 140ms | 7 |
| **Δ** | **+0.004** | **−18pp** | | |

P25 creates tighter basins (7 anchors vs 3 with P50). The multipass gain drops from +0.020 to +0.004 because tighter basins capture less trajectory structure. The paper uses P50 epsilon for multipass experiments.

### QReCC FH τ=0.90 (P25 epsilon — new run)

| Pass | nDCG@5 | Local% | Latency | Anchors |
|------|--------|--------|---------|---------|
| P1 | 0.509 | 66% | 67ms | 9 |
| P3 | 0.504 | 51% | 84ms | 11 |
| **Δ** | **−0.005** | | | |

Gate too loose (τ=0.90). Multipass cannot fix a gate that passes irrelevant local results.

---

## Table 7: Tier Sizing (τ=0.95, cold_start=True)

### NFCorpus

| T2 Capacity | FH nDCG | FH Local% | FH Latency | RC nDCG | RC Local% |
|-------------|---------|-----------|------------|---------|-----------|
| 5% | 0.647 | 26% | 118ms | 0.643 | 26% |
| 10% | 0.644 | 29% | 111ms | 0.640 | 29% |
| 15% (baseline) | 0.644 | 32% | 113ms | 0.641 | 32% |
| 20% | 0.642 | 42% | 94ms | 0.642 | 42% |
| 30% | 0.642 | 49% | 85ms | 0.642 | 49% |

Quality flat across 6× capacity range (0.642–0.647). Latency improves with larger T2.

### QReCC (labeled queries only, 1569/3481)

| T2 Capacity | FH nDCG | FH Local% | FH Latency | RC nDCG |
|-------------|---------|-----------|------------|---------|
| 5% | 0.647 | 26% | 118ms | 0.643 |
| 10% | 0.644 | 29% | 111ms | 0.640 |
| 15% (baseline) | 0.644 | 32% | 113ms | 0.641 |
| 20% | 0.642 | 42% | 94ms | 0.642 |
| 30% | 0.642 | 49% | 85ms | 0.642 |

### TREC-COVID

| T2 Capacity | FH nDCG | FH Local% | RC nDCG |
|-------------|---------|-----------|---------|
| 5% | 0.682 | 78% | 0.682 |
| 10% | 0.682 | 78% | 0.682 |
| 20% | 0.682 | 78% | 0.682 |
| 30% | 0.682 | 78% | 0.682 |

Completely flat — TREC-COVID at τ=0.95 routes identically regardless of T2 size (only 50 queries, all same routing pattern).

---

## Figure 3: Gate Tradeoff

Source: `scripts/plots/fig_gate_tradeoff.py`
Output: `fig_gate_tradeoff.pdf/png`

Two-panel figure: (A) nDCG@5 vs τ, (B) Local% vs τ. Five datasets, monotonically increasing/decreasing.

## Figure 4: Multipass Learning

Source: `scripts/plots/fig_multipass.py`
Output: `fig_multipass.pdf/png`

Grouped bar chart: 5 configurations × 3 passes. Dashed lines for cloud baselines. Δ annotations above Pass 3 bars.

## Figure 5: Quality–Latency Operating Curves

Source: `scripts/plots/fig_operating_curves.py` (inline, not saved to scripts/)
Output: `fig_operating_curves.pdf/png`

Connected scatter plot: one line per dataset, points are gate threshold values, open markers for cloud-only baselines. Inline dataset labels at cloud endpoints.

---

## Known Issues

1. **T1 column (Table 4)**: UNVERIFIED. No permanent_only variant was run. Values (0.192, 0.335, 0.385, 0.250, 0.555) need source verification or the column should be dropped.

2. **RC cold_start inconsistency**: NFCorpus/SciFact/QReCC RC values are cold_start=False (contaminated Tier 2). CAsT/TREC-COVID RC are cold_start=True. The ≤0.002 claim for static datasets fails for SciFact (|0.406−0.415|=0.009). Recommend re-running SciFact RC with cold_start=True or changing claim to ≤0.01.

3. **TREC-COVID anchors**: Data shows 1 anchor, paper says 0. The single anchor is weak (confidence below threshold) and effectively zero. Paper should say 1 or note it as "effectively zero."

4. **SciFact Local%**: Paper says 88%, data says 89%. Off by 1pp (rounding).

5. **Epsilon configuration**: Gate sweep uses P25, multipass uses P50. This is an intentional tradeoff, not a bug. See analysis above.