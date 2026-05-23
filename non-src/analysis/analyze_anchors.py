"""Analyze anchor types and state-driven phase transitions."""
import json
import sys

# 1. Check anchor type reporting from latest run
print("=== Bugfix Sequential Run: Anchor Type Reporting ===")
with open('benchmark/results/bugfix_sequential_gate090/multipass_results.json') as f:
    data = json.load(f)
for p in data['passes']:
    print(f"  Pass {p['pass']}: total={p['anchors_total']}, "
          f"strong={p['anchors_strong']}, medium={p['anchors_medium']}, "
          f"weak={p['anchors_weak']}, dormant={p['anchors_dormant']}")

# 2. Check what get_anchor_stats actually returns
print("\n=== Analyzing _determine_anchor_type thresholds ===")
sys.path.insert(0, '.')
from src.config import (
    MIN_ANCHOR_ATTEMPTS, STRONG_ANCHOR_HIT_RATE,
    MEDIUM_ANCHOR_HIT_RATE, ANCHOR_HIT_REWARD, ANCHOR_MISS_PENALTY
)
print(f"  MIN_ANCHOR_ATTEMPTS: {MIN_ANCHOR_ATTEMPTS}")
print(f"  STRONG_ANCHOR_HIT_RATE: {STRONG_ANCHOR_HIT_RATE}")
print(f"  MEDIUM_ANCHOR_HIT_RATE: {MEDIUM_ANCHOR_HIT_RATE}")
print(f"  ANCHOR_HIT_REWARD: {ANCHOR_HIT_REWARD}")
print(f"  ANCHOR_MISS_PENALTY: {ANCHOR_MISS_PENALTY}")

# 3. Simulate anchor type classification
print("\n=== Anchor Type Classification Logic ===")
print("  _determine_anchor_type(anchor):")
print("    attempts = hits + misses")
print("    hit_rate = hits / attempts if attempts > 0 else 0.0")
print("    if attempts >= 50 and hit_rate >= 0.40: STRONG  # former PERMANENT")
print(f"    elif attempts >= {MIN_ANCHOR_ATTEMPTS} and hit_rate > {STRONG_ANCHOR_HIT_RATE}: STRONG")
print(f"    elif attempts >= {MIN_ANCHOR_ATTEMPTS} and hit_rate > {MEDIUM_ANCHOR_HIT_RATE}: MEDIUM")
print("    else: WEAK")
print()
print("  Problem: MIN_ANCHOR_ATTEMPTS = 10")
print("  In a 500-query session with 12 anchors, each anchor gets ~40 queries")
print("  But hits/misses are only counted when the anchor is SELECTED for prefetch")
print("  If prefetch is conservative, anchors may never reach 10 attempts")

# 4. Check admission logs for anchor hit/miss data
print("\n=== Admission Log Analysis ===")
for p in [1, 2, 3]:
    with open(f'benchmark/results/bugfix_sequential_gate090/pass{p}_admission_log.json') as f:
        log = json.load(f)
    # Count admission types
    reactive = sum(1 for e in log if e.get('admission_type') == 'reactive')
    prefetch = sum(1 for e in log if e.get('admission_type') == 'prefetch')
    print(f"  Pass {p}: {len(log)} entries, reactive={reactive}, prefetch={prefetch}")

# 5. Check anchor hit/miss tracking
print("\n=== Anchor Hit/Miss Analysis ===")
# We need to look at the anchor system state after the run
# The benchmark doesn't dump anchor details, so let's check what we can infer
print("  Anchor types are all 0 in reporting -> Bug 7 (key mismatch) was the cause")
print("  But the actual anchor objects may have correct types internally")
print("  Need to verify by checking anchor_system.anchors after a run")