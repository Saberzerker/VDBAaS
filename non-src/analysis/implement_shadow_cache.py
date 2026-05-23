"""
Implement shadow probe T2 caching fix.

When a shadow probe fires (periodic cloud query for calibration),
also cache the cloud results in T2. This breaks the vicious cycle
where wrong-but-close docs stay in T2 forever because the gate
accepts them (high cosine) and never triggers cloud fallback.

Shadow probe cloud results are confirmed-relevant (cloud ground truth),
so they use bypass_neighborhood=True (same as reactive cache).
"""
import re

with open("src/hybrid_router.py", "r", encoding="utf-8") as f:
    content = f.read()

# ═══════════════════════════════════════════════════════════════════════
# FIX: Shadow probe T2 caching — full_hybrid method
# ═══════════════════════════════════════════════════════════════════════

old_callback_1 = '''                    def _shadow_probe_callback(future):
                        """Async: compare local vs cloud, feed gate calibration."""
                        try:
                            sp_ids, sp_scores, _ = future.result(timeout=5.0)
                            if sp_scores:
                                self._update_adaptive_threshold(float(sp_scores[0]))
                            if all_local_results and sp_ids:
                                sp_id_set = set(str(cid) for cid in (sp_ids or [])[:5])
                                local_top_id = str(all_local_results[0]["id"]) if all_local_results else ""
                                was_relevant = local_top_id in sp_id_set
                                self._hybrid_gate.record_outcome(gate_signal, was_relevant, matching_anchor_id)
                                logger.info(
                                    f"[SHADOW-PROBE] q={self.query_count} "
                                    f"local_in_cloud_top5={was_relevant} "
                                    f"gate_signal={gate_signal:.3f} "
                                    f"cloud_top_sim={float(sp_scores[0]):.3f}"
                                )
                        except Exception as e:
                            logger.warning(f"[SHADOW-PROBE] Failed: {e}")'''

new_callback_1 = '''                    def _shadow_probe_callback(future):
                        """Async: compare local vs cloud, feed gate calibration, cache cloud results in T2.

                        Per shadow-probe T2 caching fix: shadow probes already query cloud
                        for calibration. The cloud results are ground truth — confirmed relevant.
                        Caching them in T2 breaks the vicious cycle where wrong-but-close docs
                        stay in T2 forever (high cosine → gate accepts → no cloud fallback →
                        never corrected). Shadow probe results use bypass_neighborhood=True
                        (same as reactive cache) since they're confirmed-relevant.
                        """
                        try:
                            sp_ids, sp_scores, _ = future.result(timeout=5.0)
                            if sp_scores:
                                self._update_adaptive_threshold(float(sp_scores[0]))
                            if all_local_results and sp_ids:
                                sp_id_set = set(str(cid) for cid in (sp_ids or [])[:5])
                                local_top_id = str(all_local_results[0]["id"]) if all_local_results else ""
                                was_relevant = local_top_id in sp_id_set
                                self._hybrid_gate.record_outcome(gate_signal, was_relevant, matching_anchor_id)
                                logger.info(
                                    f"[SHADOW-PROBE] q={self.query_count} "
                                    f"local_in_cloud_top5={was_relevant} "
                                    f"gate_signal={gate_signal:.3f} "
                                    f"cloud_top_sim={float(sp_scores[0]):.3f}"
                                )
                            # Per shadow-probe T2 caching: cache cloud results in T2.
                            # These are confirmed-relevant (cloud ground truth), same as reactive cache.
                            if sp_ids and sp_scores:
                                try:
                                    cache_diag = self._cache_neighborhood_to_tier2(
                                        cloud_ids=[str(cid) for cid in sp_ids],
                                        cloud_scores=[float(s) for s in sp_scores],
                                        query_vector=query_vector,
                                        cluster_id=cluster_id,
                                        bypass_neighborhood=True,  # Confirmed-relevant, same as reactive
                                        source_anchor_id=matching_anchor_id,
                                    )
                                    logger.info(
                                        f"[SHADOW-PROBE-CACHE] q={self.query_count} "
                                        f"admitted={cache_diag.get('cache_admitted_count', 0)} "
                                        f"evicted={cache_diag.get('cache_evicted_count', 0)} "
                                        f"skipped_id={cache_diag.get('cache_id_skip_count', 0)} "
                                        f"skipped_t1={cache_diag.get('cache_tier1_skip_count', 0)}"
                                    )
                                except Exception as ce:
                                    logger.warning(f"[SHADOW-PROBE-CACHE] Cache failed: {ce}")
                        except Exception as e:
                            logger.warning(f"[SHADOW-PROBE] Failed: {e}")'''

if old_callback_1 in content:
    content = content.replace(old_callback_1, new_callback_1, 1)
    print("OK: Added T2 caching to full_hybrid shadow probe callback")
else:
    print("WARN: Could not find full_hybrid shadow probe callback")

# ═══════════════════════════════════════════════════════════════════════
# FIX: Shadow probe T2 caching — reactive_cache method
# ═══════════════════════════════════════════════════════════════════════

old_callback_2 = '''                def _shadow_probe_callback(future):
                    """Async callback: compare local vs cloud, feed gate calibration."""
                    try:
                        sp_ids, sp_scores, _ = future.result(timeout=5.0)
                        if sp_scores:
                            self._update_adaptive_threshold(float(sp_scores[0]))
                        if all_local_results and sp_ids:
                            sp_id_set = set(str(cid) for cid in (sp_ids or [])[:5])
                            local_top_id = str(all_local_results[0]["id"]) if all_local_results else ""
                            was_relevant = local_top_id in sp_id_set
                            self._hybrid_gate.record_outcome(gate_signal, was_relevant, matching_anchor_id)
                            logger.info(
                                f"[SHADOW-PROBE] q={self.query_count} "
                                f"local_in_cloud_top5={was_relevant} "
                                f"gate_signal={gate_signal:.3f} "
                                f"cloud_top_sim={float(sp_scores[0]):.3f}"
                            )
                    except Exception as e:
                        logger.warning(f"[SHADOW-PROBE] Failed: {e}")'''

new_callback_2 = '''                def _shadow_probe_callback(future):
                    """Async callback: compare local vs cloud, feed gate calibration, cache in T2.

                    Per shadow-probe T2 caching fix: same as full_hybrid version.
                    Cloud results are confirmed-relevant ground truth. Cache them
                    to break the vicious cycle of wrong-but-close docs in T2.
                    """
                    try:
                        sp_ids, sp_scores, _ = future.result(timeout=5.0)
                        if sp_scores:
                            self._update_adaptive_threshold(float(sp_scores[0]))
                        if all_local_results and sp_ids:
                            sp_id_set = set(str(cid) for cid in (sp_ids or [])[:5])
                            local_top_id = str(all_local_results[0]["id"]) if all_local_results else ""
                            was_relevant = local_top_id in sp_id_set
                            self._hybrid_gate.record_outcome(gate_signal, was_relevant, matching_anchor_id)
                            logger.info(
                                f"[SHADOW-PROBE] q={self.query_count} "
                                f"local_in_cloud_top5={was_relevant} "
                                f"gate_signal={gate_signal:.3f} "
                                f"cloud_top_sim={float(sp_scores[0]):.3f}"
                            )
                        # Per shadow-probe T2 caching: cache cloud results in T2.
                        if sp_ids and sp_scores:
                            try:
                                cache_diag = self._cache_neighborhood_to_tier2(
                                    cloud_ids=[str(cid) for cid in sp_ids],
                                    cloud_scores=[float(s) for s in sp_scores],
                                    query_vector=query_vector,
                                    cluster_id=cluster_id,
                                    bypass_neighborhood=True,  # Confirmed-relevant, same as reactive
                                    source_anchor_id=matching_anchor_id,
                                )
                                logger.info(
                                    f"[SHADOW-PROBE-CACHE] q={self.query_count} "
                                    f"admitted={cache_diag.get('cache_admitted_count', 0)} "
                                    f"evicted={cache_diag.get('cache_evicted_count', 0)} "
                                    f"skipped_id={cache_diag.get('cache_id_skip_count', 0)} "
                                    f"skipped_t1={cache_diag.get('cache_tier1_skip_count', 0)}"
                                )
                            except Exception as ce:
                                logger.warning(f"[SHADOW-PROBE-CACHE] Cache failed: {ce}")
                    except Exception as e:
                        logger.warning(f"[SHADOW-PROBE] Failed: {e}")'''

if old_callback_2 in content:
    content = content.replace(old_callback_2, new_callback_2, 1)
    print("OK: Added T2 caching to reactive_cache shadow probe callback")
else:
    print("WARN: Could not find reactive_cache shadow probe callback")

# ═══════════════════════════════════════════════════════════════════════
# Write the modified file
# ═══════════════════════════════════════════════════════════════════════

with open("src/hybrid_router.py", "w", encoding="utf-8") as f:
    f.write(content)

print("\nDone: shadow probe T2 caching fix applied")
