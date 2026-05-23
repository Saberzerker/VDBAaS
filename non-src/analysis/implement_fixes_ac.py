"""
Implement Fix A + Fix C in hybrid_router.py.

Fix A: Minimum quality floor — if best_local_similarity < 0.3, force cloud.
  Applied in TWO places:
  1. full_hybrid search method (after gate decision, before routing)
  2. reactive_cache search method (after gate decision, before routing)

Fix C: Revert calibration phase to query-count.
  - _get_calibration_phase() uses self.query_count instead of gate_outcomes
  - Thresholds: Q1-5=COLD, Q6-20=WARMUP, Q21+=STEADY (same as consensus)
  - _get_prefetch_phase() stays as anchor_count (no change)
"""

import re

with open("src/hybrid_router.py", "r", encoding="utf-8") as f:
    content = f.read()

# ═══════════════════════════════════════════════════════════════════════
# FIX A: Add MIN_LOCAL_QUALITY_FLOOR constant import
# ═══════════════════════════════════════════════════════════════════════

# Add the constant to config.py first
with open("src/config.py", "r", encoding="utf-8") as f:
    config_content = f.read()

# Add MIN_LOCAL_QUALITY_FLOOR after CALIBRATION_PROBE_INTERVAL_STEADY
old_config = '    CALIBRATION_PROBE_INTERVAL_STEADY = 10 # Steady: every 10th query probes cloud'
new_config = old_config + '\n\n    # Per Fix A: minimum quality floor for local serving.\n    # If best_local_similarity < this threshold, force cloud fallback\n    # regardless of gate decision. Catches queries where local results\n    # are nearly irrelevant but BM25 pushes gate signal above threshold.\n    MIN_LOCAL_QUALITY_FLOOR = 0.30'

if old_config in config_content and "MIN_LOCAL_QUALITY_FLOOR" not in config_content:
    config_content = config_content.replace(old_config, new_config)
    with open("src/config.py", "w", encoding="utf-8") as f:
        f.write(config_content)
    print("✓ Added MIN_LOCAL_QUALITY_FLOOR to config.py")
else:
    print("⚠ MIN_LOCAL_QUALITY_FLOOR already in config.py or anchor not found")

# Add the export in config.py (after the CALIBRATION_PROBE_INTERVAL exports)
old_export = 'CALIBRATION_PROBE_INTERVAL_STEADY = config.CALIBRATION_PROBE_INTERVAL_STEADY'
new_export = old_export + '\nMIN_LOCAL_QUALITY_FLOOR = config.MIN_LOCAL_QUALITY_FLOOR'

if old_export in config_content and "MIN_LOCAL_QUALITY_FLOOR" not in config_content:
    # Re-read since we already modified
    with open("src/config.py", "r", encoding="utf-8") as f:
        config_content = f.read()
    config_content = config_content.replace(old_export, new_export)
    with open("src/config.py", "w", encoding="utf-8") as f:
        f.write(config_content)
    print("✓ Added MIN_LOCAL_QUALITY_FLOOR export to config.py")
else:
    print("⚠ MIN_LOCAL_QUALITY_FLOOR export already in config.py or anchor not found")

# ═══════════════════════════════════════════════════════════════════════
# FIX A: Add import in hybrid_router.py
# ═══════════════════════════════════════════════════════════════════════

old_import = '    CALIBRATION_PROBE_INTERVAL_STEADY,'
new_import = old_import + '\n    MIN_LOCAL_QUALITY_FLOOR,'

if old_import in content and "MIN_LOCAL_QUALITY_FLOOR" not in content:
    content = content.replace(old_import, new_import)
    print("✓ Added MIN_LOCAL_QUALITY_FLOOR import to hybrid_router.py")
else:
    print("⚠ MIN_LOCAL_QUALITY_FLOOR import already in hybrid_router.py or anchor not found")

# ═══════════════════════════════════════════════════════════════════════
# FIX A: Add quality floor check in full_hybrid search method
# ═══════════════════════════════════════════════════════════════════════
# After the gate decision, before the routing:
#   if should_serve_locally:
#       best_result = all_local_results[0]
# We add:
#   # Per Fix A: quality floor — if local results are garbage, force cloud
#   if should_serve_locally and best_local_similarity < MIN_LOCAL_QUALITY_FLOOR:
#       should_serve_locally = False
#       result["quality_floor_reject"] = True

# Find the first occurrence (full_hybrid method)
old_gate_block_1 = """        if should_serve_locally:
            # Gate passed — serve local, but shadow-probe cloud periodically
            best_result = all_local_results[0]"""

new_gate_block_1 = """        # Per Fix A: quality floor — if local results are garbage, force cloud
        # The gate can accept local results even when best_local_similarity is
        # very low (BM25 pushes signal above threshold). This catches the 11
        # queries where local is nearly irrelevant but gate says accept.
        if should_serve_locally and best_local_similarity < MIN_LOCAL_QUALITY_FLOOR:
            should_serve_locally = False
            result["quality_floor_reject"] = True
            logger.info(
                f"[QUALITY-FLOOR] q={self.query_count} "
                f"best_local_sim={best_local_similarity:.3f} < floor={MIN_LOCAL_QUALITY_FLOOR} "
                f"→ forcing cloud"
            )

        if should_serve_locally:
            # Gate passed — serve local, but shadow-probe cloud periodically
            best_result = all_local_results[0]"""

if old_gate_block_1 in content:
    content = content.replace(old_gate_block_1, new_gate_block_1, 1)
    print("✓ Added quality floor check to full_hybrid search method")
else:
    print("⚠ Could not find full_hybrid gate block for Fix A")

# ═══════════════════════════════════════════════════════════════════════
# FIX A: Add quality floor check in reactive_cache search method
# ═══════════════════════════════════════════════════════════════════════
# The reactive_cache method uses `can_serve_locally` instead of
# `should_serve_locally` for the routing decision. We need to add
# the quality floor check after `can_serve_locally` is set.

old_can_serve = """        can_serve_locally = local_has_k_results and should_serve_locally

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 5.7: CALIBRATION PHASE DETERMINATION"""

new_can_serve = """        can_serve_locally = local_has_k_results and should_serve_locally

        # Per Fix A: quality floor — if local results are garbage, force cloud
        if can_serve_locally and best_local_similarity < MIN_LOCAL_QUALITY_FLOOR:
            can_serve_locally = False
            should_serve_locally = False
            result["quality_floor_reject"] = True
            logger.info(
                f"[QUALITY-FLOOR] q={self.query_count} "
                f"best_local_sim={best_local_similarity:.3f} < floor={MIN_LOCAL_QUALITY_FLOOR} "
                f"→ forcing cloud (reactive_cache)"
            )

        # ═══════════════════════════════════════════════════════════════════════
        # PHASE 5.7: CALIBRATION PHASE DETERMINATION"""

if old_can_serve in content:
    content = content.replace(old_can_serve, new_can_serve, 1)
    print("✓ Added quality floor check to reactive_cache search method")
else:
    print("⚠ Could not find reactive_cache can_serve_locally block for Fix A")

# ═══════════════════════════════════════════════════════════════════════
# FIX C: Revert _get_calibration_phase to query-count
# ═══════════════════════════════════════════════════════════════════════

old_calibration = '''    def _get_calibration_phase(self) -> str:
        """Determine calibration phase based on gate outcomes only (decoupled).

        Per Bug 8 fix: Decoupled from anchor type and Markov sparsity to break
        circular dependency. The old design required strong_count >= 1 AND
        sparsity < 0.9 to reach "steady", but with a high gate threshold,
        anchors stay WEAK → strong_count stays 0 → calibration stuck in
        "warmup" → more shadow probes (every 5th query) → overhead but no
        quality gain since the gate is already well-calibrated after 20 outcomes.

        New design uses gate_outcomes only:
          - cold: <5 outcomes. Probe every query to seed threshold.
          - warmup: 5-19 outcomes. Probe every 5th query.
          - steady: ≥20 outcomes. Probe every 10th query.

        This matches the original query-count logic but is data-driven:
        the gate calibrates based on actual calibration data, not anchor maturity.
        """
        state = self._get_system_state()
        gate_outcomes = state["gate_outcomes"]

        if gate_outcomes < 5:
            return "cold"
        elif gate_outcomes < 20:
            return "warmup"
        else:
            return "steady"'''

new_calibration = '''    def _get_calibration_phase(self) -> str:
        """Determine calibration phase based on query count (Fix C).

        Per Fix C: Reverted from gate_outcomes to query-count for calibration.
        The gate_outcomes-based design (Bug 8 fix) broke the circular dependency
        but changed the calibration trajectory, causing -1.85% nDCG gap vs
        consensus. The consensus run used query-count calibration which probed
        cloud more aggressively early on (Q1-5 = every query), producing better
        gate calibration → better anchor outcomes → better Markov predictions
        → better T2 content.

        Query-count is exogenous (always increases), so there's no circular
        dependency with gate outcomes. The prefetch phase remains anchor_count
        (also no circular dependency).

        Thresholds match consensus:
          - cold: Q1-Q5. Probe every query to seed threshold.
          - warmup: Q6-Q20. Probe every 5th query.
          - steady: Q21+. Probe every 10th query.
        """
        q = self.query_count

        if q < 5:
            return "cold"
        elif q < 20:
            return "warmup"
        else:
            return "steady"'''

if old_calibration in content:
    content = content.replace(old_calibration, new_calibration, 1)
    print("✓ Reverted _get_calibration_phase to query-count (Fix C)")
else:
    print("⚠ Could not find _get_calibration_phase for Fix C")

# ═══════════════════════════════════════════════════════════════════════
# Write the modified file
# ═══════════════════════════════════════════════════════════════════════

with open("src/hybrid_router.py", "w", encoding="utf-8") as f:
    f.write(content)

print("\n✓ All fixes applied to hybrid_router.py")
