---
title: QReCC Competitive Assignment Breakthrough
date: 2026-05-02
type: milestone
status: active
related: "[[NFCorpus_Anchor_Sweep_Dead_End]]", "[[QReCC_Session_Pipeline]]"
---

# QReCC Competitive Assignment Breakthrough

## Problem
Mega-anchor problem: single anchor absorbs all queries, making prediction accuracy
meaningless (99.8%) and Markov transitions impossible (0 transitions).

## Root Cause
`find_matching_anchor()` used `effective_threshold = min(radius + epsilon, max_radius)`.
As radius grew to max_radius (0.2773), the threshold exceeded the across-session
distance gap (P25=0.2716), absorbing all queries into one basin.

## Fix: Competitive Assignment (epsilon-only gating)
Three changes to `anchor_system.py`:

1. **`find_matching_anchor()`**: Returns anchor only if `dist <= epsilon`.
   If closest anchor is farther than epsilon, returns None → new anchor created.
   This is competitive assignment: queries choose the closest anchor within epsilon,
   or form a new anchor.

2. **`belongs_to()`**: Uses `dist <= epsilon` (not `radius + epsilon`).

3. **`update_anchor()`**: Radius capped at epsilon (diagnostic-only, not used in matching).

4. **`configure_from_corpus_shape()`**: Added `session_ids` parameter.
   When provided, epsilon = P75 of within-session distances (topic coherence),
   max_radius = P95 of within-session distances. For QReCC:
   - epsilon = 0.1639 (P75 within-session)
   - max_radius = 0.2542 (P95 within-session, now vestigial)

## Results

| Metric | v1 (mega-anchor) | v5 (competitive) | Cloud-only |
|--------|------------------|-------------------|------------|
| Anchors | 1 | **96** | N/A |
| Anchor types | 1 Permanent | 8P/27S/61W | N/A |
| Markov transitions | 0 | **132** | N/A |
| Prediction accuracy | 99.8% (fake) | **56.1%** (real) | N/A |
| nDCG@5 | 0.4954 | **0.5257** | 0.6738 |
| MRR@5 | 0.4799 | **0.5100** | 0.6426 |
| Avg latency | 92.7ms | **48.3ms** | 168.3ms |
| P50 latency | 2.9ms | **2.9ms** | 167.6ms |
| Local hit rate | 74.5% | **73.9%** | 0% |
| Turn-1 local | 49.4% | **50.2%** | 0% |
| Later-turn local | 78.8% | **77.9%** | 0% |

## Key Insight
**max_radius is vestigial.** With epsilon-only gating, max_radius doesn't appear
in any matching decision. Epsilon is the single knob: "queries within this cosine
distance of an anchor centroid belong to that anchor."

## Remaining Gap
nDCG@5 still -22% vs cloud (0.5257 vs 0.6738). Local hits serve stale/wrong
results because Tier 2 prefetches aren't topic-targeted enough. The anchor system
is now structurally correct — the quality gap is a Tier 2 caching issue, not
an anchor issue.

## Next Steps
1. Analyze per-turn quality: does nDCG improve over turns within a session?
2. Tune epsilon: try P50 within-session (0.1359) for tighter basins
3. Investigate Tier 2 admission: are prefetched vectors relevant to the query?