# 🔴 CRITICAL CODE REVIEW: Hybrid Retrieval Gate Logic

**Date:** 2026-05-12  
**Reviewer:** Claude Code Review  
**Scope:** Hybrid gate logic for full_hybrid/reactive_cache quality collapse  
**Severity:** CRITICAL — System serving 100% local with 0.038 nDCG instead of ~0.5+

---

## Executive Summary

The VDB system has a **fundamental architectural bug** causing catastrophic quality collapse:

- **full_hybrid variant:** nDCG=0.038 (expected ~0.5+) — serves 100% local, never falls back to cloud
- **reactive_cache variant:** nDCG=0.042 — same broken pattern
- **parallel_hybrid variant:** nDCG=0.459 — works correctly because it has calibration and forced cloud probes

**Root cause:** `full_hybrid` and `reactive_cache` use a **naive cosine-only threshold comparison** while the hybrid BM25+cosine gate is **only implemented for parallel_hybrid**. Without forced cloud queries, the adaptive threshold never calibrates, causing permanent local-only serving.

---

## Critical Bugs Found

### 🔴 BUG 1: No Hybrid Gate for full_hybrid/reactive_cache (CRITICAL)

**Location:** `src/hybrid_router.py:486`

**Current Code:**
```python
if all_local_results and best_local_similarity >= self._adaptive_threshold:
    # serve locally (full_hybrid/reactive_cache path)
    best_result = all_local_results[0]
    # ...return local results
```

**Problem:**
- This path compares **cosine similarity only** to a single threshold
- The hybrid gate (BM25+cosine) initialized at line 131 is **never called**
- BM25 lexical relevance scores are completely ignored
- No fusion of semantic (cosine) + lexical (BM25) signals

**Why this breaks full_hybrid:**
```
Local cosine on NFCorpus: typically 0.87-0.92
Adaptive threshold: starts at 0.75
Comparison: 0.87 >= 0.75 → PASS (every query)
Gate never executes → BM25 never computed
Irrelevant documents with high cosine are served to user
```

**Contrast with parallel_hybrid (working):**
```python
# Lines 785-789 in _search_parallel_hybrid:
gate_signal, should_serve_locally, gate_diagnostics = self._hybrid_gate.gate(
    query_text=query_text,
    doc_ids=local_ids,
    cosine_scores=cosine_scores,
)
# gate_signal = 0.7 * max(cosine) + 0.3 * sigmoid(max_bm25 / 5.0)
# Result: better filtering, nDCG=0.459
```

**Impact:**
- ❌ No BM25 disambiguation when cosine matches multiple irrelevant documents
- ❌ No fusion of semantic + lexical signals
- ❌ Irrelevant documents with high vector similarity are returned

**Fix:**
```python
# BEFORE cloud fallback (around line 475-550):
if all_local_results and len(all_local_results) >= k:
    # Apply hybrid gate to full_hybrid too
    local_ids = [str(r["id"]) for r in all_local_results[:k]]
    cosine_scores = [
        self._distance_to_similarity(float(r["score"])) 
        for r in all_local_results[:k]
    ]
    
    try:
        gate_signal, should_serve_locally, gate_diagnostics = self._hybrid_gate.gate(
            query_text=query_text,
            doc_ids=local_ids,
            cosine_scores=cosine_scores,
        )
        result.update({
            "gate_signal": gate_signal,
            "gate_threshold": gate_diagnostics.get("threshold", 0.0),
            "gate_best_cosine": gate_diagnostics.get("best_cosine", 0.0),
            "gate_best_bm25_raw": gate_diagnostics.get("best_bm25_raw", 0.0),
        })
        
        if should_serve_locally:
            # serve local with quality signal
            ...return local results...
        else:
            # fall through to cloud fallback (line 550)
    except Exception as e:
        logger.warning(f"[GATE] Hybrid gate failed: {e}, forcing cloud")
        should_serve_locally = False
```

---

### 🔴 BUG 2: Adaptive Threshold Never Calibrates (Feedback Loop Collapse)

**Location:** `src/hybrid_router.py:192-227` (update logic), `:486` (usage), `:582` (only update point)

**Problem:**
1. Adaptive threshold starts at `LOCAL_CONFIDENCE_THRESHOLD = 0.75`
2. Local cosine similarities are 0.87-0.92 (E5-base-v2 on NFCorpus)
3. Since `0.87 >= 0.75`, gate **always passes** → local result served
4. Cloud is **never queried** (only happens at line 550, if local fails)
5. `_update_adaptive_threshold()` is **never called** (only at line 582 in cloud fallback)
6. Threshold stays at 0.75 forever → permanent 100% local serving

**Evidence in code:**

```python
# Line 139: Initialize threshold
self._adaptive_threshold = float(LOCAL_CONFIDENCE_THRESHOLD)  # 0.75

# Line 486: Gate decision - if cosine >= threshold, serve local
if all_local_results and best_local_similarity >= self._adaptive_threshold:
    # serve local immediately

# Line 550: Cloud fallback - only reached if gate FAILS
# STEP 5: No local hit → Fallback to TIER 3 (Cloud)
logger.debug(f"[ROUTER] Local miss...")
cloud_ids, cloud_scores, cloud_latency_ms = self.cloud_vdb.search(...)

# Line 582: Update threshold - only when cloud completes
if cloud_scores:
    self._update_adaptive_threshold(float(cloud_scores[0]))
```

**The Feedback Loop Collapse:**
```
Query 1: cosine=0.87 >= threshold(0.75) → serve local ✓
         Cloud never executes → threshold not updated
         threshold stays 0.75

Query 2: cosine=0.89 >= threshold(0.75) → serve local ✓
         Cloud never executes → threshold not updated
         threshold stays 0.75

Query N: Same pattern repeats forever
         User sees increasingly poor results
         Threshold never rises because it's never calibrated
```

**Contrast with parallel_hybrid (working):**

Lines 819-841 force calibration:
```python
calibration_phase = self._get_calibration_phase()
shadow_probe = self._should_shadow_probe()

if calibration_phase == "cold":  # Q1-Q5
    # Force cloud query for every query
    cloud_ids, cloud_scores, _ = cloud_future.result()
    self._update_adaptive_threshold(float(cloud_scores[0]))  # Calibrate!

if calibration_phase == "warmup":  # Q6-Q20
    if shadow_probe and self.query_count % 5 == 0:  # Every 5th query
        cloud_future.add_done_callback(_calibration_callback)
        # Cloud runs in background, threshold calibrates
```

**Why this matters:**
The adaptive threshold needs **ground truth signal** to calibrate:
- Without cloud queries, it never learns what cloud's top-1 similarity is
- Without knowing cloud quality, it can't adapt to match cloud precision
- The 0.75 threshold is a blind guess suitable only for initial startup

**Impact:**
- ❌ 100% local serving regardless of actual quality
- ❌ Zero adaptation to corpus properties (E5-base has different similarity range on NFCorpus vs TREC-COVID)
- ❌ Threshold never rises even when local results become irrelevant

**Fix:**
Add cold-start and shadow-probe calibration to full_hybrid:

```python
# In search() method, after local gate decision:

calibration_phase = self._get_calibration_phase()
shadow_probe = self._should_shadow_probe()

if calibration_phase == "cold" and self.query_count <= 5:
    # Q1-Q5: Force cloud for calibration (even if local passed)
    logger.info(f"[COLD] Q{self.query_count}: Forcing cloud for calibration")
    cloud_ids, cloud_scores, _ = self.cloud_vdb.search(query_vector, k)
    self._update_adaptive_threshold(float(cloud_scores[0]))  # Calibrate!
    # Serve cloud, not local, during cold start
    return cloud_result
    
elif should_serve_locally and shadow_probe and self.query_count % 10 == 0:
    # Warmup/steady: shadow-probe cloud asynchronously
    cloud_future = self.tier_search_executor.submit(
        self.cloud_vdb.search, query_vector, k
    )
    def _calibration_callback(future):
        try:
            sp_ids, sp_scores, _ = future.result(timeout=5.0)
            if sp_scores:
                self._update_adaptive_threshold(float(sp_scores[0]))
        except: pass
    cloud_future.add_done_callback(_calibration_callback)
```

---

### 🔴 BUG 3: reactive_cache Has No Cloud Fallback Mechanism

**Location:** `src/hybrid_router.py:105-106`

**Problem:**
```python
if self.routing_mode == "reactive_cache":
    prefetch_enabled = False
```

reactive_cache disables prefetch but inherits the same broken gate logic:
- No hybrid gate (BUG 1)
- No adaptive threshold calibration (BUG 2)
- Only difference: prefetch disabled

Result: **100% local serving with no quality improvement mechanism**, same as full_hybrid.

The variant is meant to be "reactive only" (cache on-demand, no prefetch), but it still needs:
1. Proper gate (hybrid BM25+cosine)
2. Calibration (shadow probes or cold-start forcing)
3. Intentional cloud fallback to trigger reactive caching

**Current state:**
```python
# Line 612-620: Cache neighborhood only AFTER cloud fallback
if (cloud_ids and cloud_scores and 
    self.routing_mode in ("full_hybrid", "reactive_cache")):
    # Cache to Tier 2
    ...
```

This caching logic is unreachable for reactive_cache because cloud is never queried (same as full_hybrid).

**Fix:**
Same as BUG 1 + BUG 2 fixes — reactive_cache needs the hybrid gate and calibration to reach the cloud fallback that enables reactive caching.

---

### 🟡 BUG 4: No Cold-Start Calibration Phase

**Location:** `src/hybrid_router.py:486-547` (full_hybrid path lacks cold phase logic)

**Problem:**
- parallel_hybrid has explicit cold phase (lines 851-975) that serves cloud Q1-Q5
- full_hybrid has **no cold phase** — immediately tries local serving

If Q1's local cosine is 0.87+:
- Gate passes (BUG 1 — no gate anyway)
- Cloud never queried
- `_adaptive_threshold` stays at 0.75 forever
- System has **zero ground truth** about cloud quality

**Why this matters:**
- The threshold 0.75 is a configuration guess, not calibrated to the corpus
- Without at least one cloud query, the system is flying blind
- The precision window in AdaptiveThreshold (50-query window) needs seed data

**Impact:**
- ❌ Threshold never adapts even if local quality is terrible
- ❌ No feedback signal about corpus difficulty
- ❌ System can't distinguish "easy corpus" from "hard corpus"

**Fix:**
Force cloud queries Q1-Q5:
```python
if self.query_count <= 5 and self.routing_mode in ("full_hybrid", "reactive_cache"):
    # Cold phase: force cloud for calibration
    cloud_ids, cloud_scores, _ = self.cloud_vdb.search(query_vector, k)
    self._update_adaptive_threshold(float(cloud_scores[0]))
    return cloud_result  # Serve cloud, not local
```

---

### 🟡 BUG 5: Threshold Mismatch Between Router and Gate

**Location:** `src/hybrid_router.py:139` vs `src/reranker.py:467-475`

**Problem:**
The router maintains **two separate threshold objects**:

1. **Router's threshold:** `self._adaptive_threshold` (line 139)
   - Starts at 0.75 (LOCAL_CONFIDENCE_THRESHOLD)
   - Updated via EMA (lines 192-227)
   - Used for full_hybrid decisions (line 486)

2. **Gate's threshold:** `HybridGate.adaptive_threshold` (line 467, reranker.py)
   - Starts at 0.70 (GATE_INITIAL_THRESHOLD)
   - Updated via precision window (lines 380-412)
   - Used by parallel_hybrid (line 528)

These are decoupled:
```python
# Router's threshold (line 486)
if best_local_similarity >= self._adaptive_threshold:  # 0.75

# Gate's threshold (parallel_hybrid line 528)
should_serve = gate_signal >= self.adaptive_threshold.threshold  # 0.70
```

For parallel_hybrid, the gate's threshold applies (and it has precision-window calibration).  
For full_hybrid, the router's threshold applies (but it never calibrates without cloud).

**Impact:**
- ❌ Inconsistent behavior between variants
- ❌ Gate has sophisticated precision tracking, but router's simple EMA is used for 2/3 variants
- ❌ Hard to reason about which threshold applies where

**Fix:**
Use the gate's AdaptiveThreshold everywhere:
```python
# In full_hybrid path (after BUG 1 fix):
should_serve = gate_signal >= self._hybrid_gate.adaptive_threshold.threshold

# Record outcome for gate calibration:
if not should_serve:
    # Local was available but gate rejected it
    self._hybrid_gate.record_outcome(gate_signal, was_relevant=...)
```

---

### 🟡 BUG 6: Missing Query Text Validation for BM25

**Location:** `src/hybrid_router.py:304, 785-789`

**Problem:**
The hybrid gate requires `query_text` for BM25 scoring:
```python
# Line 785
gate_signal, should_serve_locally, _ = self._hybrid_gate.gate(
    query_text=query_text,  # <-- Required, must not be empty
    doc_ids=local_ids,
    cosine_scores=cosine_scores,
)
```

But `query_text` is optional (default empty string) in the search method signature:
```python
# Line 304
def search(
    self,
    query_vector: np.ndarray,
    query_id: str,
    query_text: str = "",  # <-- Optional, can be empty!
    k: int = DEFAULT_SEARCH_K,
) -> Dict:
```

If `query_text=""`:
1. BM25 tokenizer gets empty string (line 324-336 in reranker.py)
2. No tokens → no BM25 scores computed
3. `best_bm25_norm` becomes sigmoid(0) = 0.5
4. Gate becomes: `gate_signal = 0.7 * cosine + 0.3 * 0.5` → mostly cosine

This silently degrades the gate to **cosine-only**, defeating the hybrid fusion.

**In benchmark.py:**
- Lines 323-341: Corpus texts ARE loaded for router
- Line 702: Query text IS passed to search()

So for benchmarks it's fine. But production code calling search() without query_text would fail silently.

**Fix:**
```python
# In search() method:
if not query_text:
    logger.warning(
        f"[GATE] query_text empty for {query_id}; "
        f"BM25 disabled, falling back to cosine-only threshold"
    )
    # Skip hybrid gate, use cosine-only
    if best_local_similarity >= COSINE_ONLY_THRESHOLD:
        return local_result
    else:
        return cloud_result

# OR enforce it's required:
if not query_text:
    raise ValueError(
        f"query_text required for hybrid gate in {self.routing_mode} variant"
    )
```

---

## Broken Flows Analysis

### Flow 1: full_hybrid (BROKEN - Serves 100% Local)

```
┌─ Query ──────────────────────────────────────────┐
│                                                   │
├─ Local Search (T1+T2 parallel) ────────────────┤
│  T1: 300 vectors                                 │
│  T2: ~700 vectors (learning cache)               │
│  Result: best_local_similarity = 0.87            │
│                                                   │
├─ Gate Decision ─────────────────────────────────┤
│  ❌ NO HYBRID GATE (missing)                      │
│  ❌ Just cosine comparison:                       │
│     0.87 >= threshold(0.75) ✓ PASS               │
│  ❌ BM25 never computed                           │
│  ❌ No quality signal from lexical overlap        │
│                                                   │
├─ Decision ──────────────────────────────────────┤
│  ✗ Serve local: irrelevant document with high   │
│    cosine similarity to query embedding          │
│                                                   │
└─ Result: nDCG=0.038 (should be ~0.5+) ──────────┘

Feedback loop: No cloud → no threshold calibration → threshold stuck → no cloud
```

### Flow 2: reactive_cache (BROKEN - Same as full_hybrid)

```
Same as full_hybrid, but with prefetch disabled.
Reactive caching unreachable because cloud never queried.
```

### Flow 3: parallel_hybrid (WORKS - Uses Hybrid Gate + Calibration)

```
┌─ Query ──────────────────────────────────────────┐
│                                                   │
├─ Local Search ─────────────────────────────────┤
│  Result: best_local_similarity = 0.87            │
│                                                   │
├─ Hybrid Gate (Phase 5) ────────────────────────┤
│  ✓ Cosine: max(cosine_scores) = 0.87            │
│  ✓ BM25: score(query, doc_ids) → max=2.5       │
│  ✓ Normalize BM25: sigmoid(2.5/5.0) = 0.73     │
│  ✓ Fusion: 0.7*0.87 + 0.3*0.73 = 0.83          │
│  Threshold: 0.90                                 │
│  Decision: 0.83 < 0.90 → CLOUD FALLBACK        │
│                                                   │
├─ Cloud Query ──────────────────────────────────┤
│  Speculative parallel search (already in-flight) │
│  Result: cloud_top_1 = 0.92                      │
│                                                   │
├─ Calibration ──────────────────────────────────┤
│  Phase-based:                                    │
│  - Cold (Q1-Q5): Every query                     │
│  - Warmup (Q6-Q20): Every 5th query             │
│  - Steady (Q21+): Every 10th query              │
│  ✓ Shadow probe: local rejected → cloud took it │
│  ✓ Threshold updated: adaptive_threshold → 0.88 │
│                                                   │
├─ Decision ──────────────────────────────────────┤
│  ✓ Serve cloud: high-quality result             │
│  ✓ Cache to Tier 2: future queries benefit      │
│                                                   │
└─ Result: nDCG=0.459 ✓ (target achieved) ────────┘

Virtuous loop: Cloud queries calibrate threshold → threshold rises → gate rejects bad local → quality improves → prefetch learns → T2 improves
```

---

## Code Quality Issues

### Issue 1: Dead Code - Unused Hybrid Gate in full_hybrid

**Location:** `src/hybrid_router.py:131`

```python
self._hybrid_gate = get_hybrid_gate()  # Initialized but never called for full_hybrid
```

For full_hybrid/reactive_cache, this gate object is created but never used. Only parallel_hybrid calls it (line 785).

**Fix:** Either use it everywhere or initialize conditionally.

### Issue 2: Confusing Comments

**Location:** `src/hybrid_router.py:490-495`

```python
# Per Phase 5.7: Shadow probe calibration replaces the old
# _calibration_queries_remaining mechanism. The new system uses
# phase-based intervals in _search_parallel_hybrid(). This
# confidence-gated path (full_hybrid/reactive_cache) does NOT
# do shadow probing — it relies on the adaptive threshold EMA
# which is updated when cloud fallbacks occur naturally.
```

This comment explains WHY full_hybrid doesn't have calibration, but doesn't explain that this is BROKEN. It reads like a design decision, not a bug.

**Fix:** Clarify that this is a known limitation:
```python
# TODO: full_hybrid lacks shadow-probe calibration.
# This causes feedback loop collapse (see GitHub #XXX).
# Threshold never rises because cloud is only queried on local miss,
# which never happens if cosine > 0.75 threshold.
```

### Issue 3: Inconsistent Error Handling

**Location:** `src/hybrid_router.py:798-801`

```python
# In parallel_hybrid
try:
    gate_signal, should_serve_locally, gate_diagnostics = self._hybrid_gate.gate(...)
except Exception as e:
    logger.warning(f"[GATE] Hybrid gate failed, forcing cloud: {e}")
    should_serve_locally = False  # Fall back to cloud on error
```

Good error handling in parallel_hybrid. But if BUG 1 is fixed and full_hybrid calls the gate, this try/except is essential. Currently missing.

---

## Performance Analysis

### Latency Impact

**Hybrid gate cost:** ~0.1ms (BM25 scoring for 10 docs)  
**Network cost:** ~200ms (cloud query)  
**User impact if gate rejects local:** +199.9ms to user latency

But the alternative is serving irrelevant results (nDCG=0.038), which is worse.

### Cache Efficiency

**Current full_hybrid:** 100% local serving
- No cloud queries → reactive cache never populates
- No prefetch → Tier 2 stays empty or fills slowly
- Result: no learning, quality doesn't improve

**Expected after fixes:** ~90% local (warmup/steady), ~10% cloud (cold + shadow probes)
- Cloud queries enable reactive caching
- Prefetch populates T2 predictively
- Result: quality improves as system learns

---

## Test Coverage

**Current gaps:**
1. No test for "gate rejects irrelevant documents despite high cosine"
2. No test for "threshold calibration with cloud feedback"
3. No test comparing full_hybrid vs parallel_hybrid quality

**Recommended tests:**
```python
def test_full_hybrid_uses_bm25_gate():
    """Verify full_hybrid uses hybrid gate, not cosine-only."""
    result = router.search(query, mode="full_hybrid")
    assert result["gate_signal"] is not None  # Gate ran
    assert result["gate_best_bm25_raw"] >= 0  # BM25 computed

def test_threshold_calibration_on_cloud_feedback():
    """Verify threshold rises when cloud quality exceeds local."""
    initial_threshold = router._adaptive_threshold
    # Force cloud query with better results
    router._update_adaptive_threshold(0.95)  # Cloud top-1 sim
    assert router._adaptive_threshold > initial_threshold

def test_reactive_cache_fallback_on_gate_rejection():
    """Verify reactive_cache requests cloud when gate rejects local."""
    # Query where local has high cosine but low BM25
    result = router.search(query, mode="reactive_cache")
    assert result["source"] in ("tier3_cloud", "tier2_dynamic")
```

---

## Recommendations

### Immediate (Critical - Fix This Week)

1. **Apply BUG 1 fix:** Use hybrid gate for full_hybrid/reactive_cache
   - Estimated effort: 2-3 hours
   - Estimated impact: nDCG 0.038 → 0.3+

2. **Apply BUG 2 fix:** Add cold-start and shadow-probe calibration
   - Estimated effort: 2-3 hours
   - Estimated impact: nDCG 0.3+ → 0.4+

3. **Test against NFCorpus benchmark**
   - Run `python benchmark/benchmark.py --variant full_hybrid --mode quick`
   - Verify nDCG rises from 0.038 to target

### Short-term (Important)

4. Apply BUG 5 fix: Consolidate adaptive thresholds
5. Apply BUG 4 fix: Validate query_text before gate
6. Add test coverage for gate rejection paths

### Medium-term (Nice to Have)

7. Remove dead code (BUG 5 fix removes `_adaptive_threshold` duplication)
8. Document calibration strategy in THEORY.md
9. Add telemetry for "gate rejections due to BM25" vs "due to cosine"

---

## Sign-off

**Status:** 🔴 BLOCKING  
**Recommendation:** Do not merge full_hybrid or reactive_cache variants until bugs 1-2 are fixed.

The architectural issue is clear: full_hybrid is trying to use an adaptive threshold mechanism that cannot self-correct without forced cloud queries. Without those queries, the system is doomed to serve 100% local regardless of quality.

**Parallel_hybrid is production-ready** (nDCG=0.459). Use it as the baseline until full_hybrid/reactive_cache are fixed.

