"""
Deep analysis of anchor type classification and state-driven phases.
"""
import json

# Constants from anchor_system.py
MIN_ANCHOR_ATTEMPTS = 20
MEDIUM_ANCHOR_HIT_RATE = 0.10
STRONG_ANCHOR_HIT_RATE = 0.25
ANCHOR_HIT_REWARD = 1.0
ANCHOR_MISS_PENALTY = 0.5

# Constants from config.py (query-count-based phases)
COLD_START_QUERIES = 5
WARMUP_QUERIES = 20
CALIBRATION_COLD_QUERIES = 5
CALIBRATION_WARMUP_QUERIES = 20

print("=" * 70)
print("ANCHOR TYPE CLASSIFICATION ANALYSIS")
print("=" * 70)

print(f"\n--- Classification Thresholds ---")
print(f"MIN_ANCHOR_ATTEMPTS = {MIN_ANCHOR_ATTEMPTS}")
print(f"STRONG_ANCHOR_HIT_RATE = {STRONG_ANCHOR_HIT_RATE}")
print(f"MEDIUM_ANCHOR_HIT_RATE = {MEDIUM_ANCHOR_HIT_RATE}")
print(f"ANCHOR_HIT_REWARD = {ANCHOR_HIT_REWARD}")
print(f"ANCHOR_MISS_PENALTY = {ANCHOR_MISS_PENALTY}")

print(f"\n--- Classification Logic ---")
print(f"  attempts >= 50 AND hit_rate >= 0.40  -> STRONG (former PERMANENT)")
print(f"  attempts >= {MIN_ANCHOR_ATTEMPTS} AND hit_rate > {STRONG_ANCHOR_HIT_RATE}  -> STRONG")
print(f"  attempts >= {MIN_ANCHOR_ATTEMPTS} AND hit_rate > {MEDIUM_ANCHOR_HIT_RATE}  -> MEDIUM")
print(f"  otherwise  -> WEAK")

print(f"\n--- State-Driven Phase Thresholds ---")
print(f"  COLD_START_QUERIES = {COLD_START_QUERIES}")
print(f"  WARMUP_QUERIES = {WARMUP_QUERIES}")
print(f"  CALIBRATION_COLD_QUERIES = {CALIBRATION_COLD_QUERIES}")
print(f"  CALIBRATION_WARMUP_QUERIES = {CALIBRATION_WARMUP_QUERIES}")

# Load admission logs
print(f"\n--- Admission Log Analysis ---")
for p in [1, 2, 3]:
    with open(f'benchmark/results/bugfix_sequential_gate090/pass{p}_admission_log.json') as f:
        log = json.load(f)

    anchor_admissions = {}
    for entry in log:
        aid = entry.get('anchor_id', -1)
        if aid not in anchor_admissions:
            anchor_admissions[aid] = {'reactive': 0, 'prefetch': 0, 'total': 0}
        atype = entry.get('admission_type', 'unknown')
        if atype == 'reactive':
            anchor_admissions[aid]['reactive'] += 1
        elif atype == 'prefetch':
            anchor_admissions[aid]['prefetch'] += 1
        anchor_admissions[aid]['total'] += 1

    print(f"\n  Pass {p}: {len(log)} total admissions, {len(anchor_admissions)} anchors")
    for aid in sorted(anchor_admissions.keys()):
        ad = anchor_admissions[aid]
        print(f"    Anchor {aid}: reactive={ad['reactive']}, prefetch={ad['prefetch']}, total={ad['total']}")

# Hit/miss accumulation analysis
print(f"\n--- Hit/Miss Accumulation Analysis ---")
print(f"  500 queries / 12 anchors = ~42 queries per anchor")
print(f"  But hits/misses only accumulate when:")
print(f"    - strengthen_anchor() called on gate acceptance (hit)")
print(f"    - weaken_anchor() called on gate rejection (miss)")
print(f"    - absorb_query() broadcast signal (small hit/miss)")
print(f"")
print(f"  MIN_ANCHOR_ATTEMPTS = {MIN_ANCHOR_ATTEMPTS}")
print(f"  If each anchor gets ~42 queries but only ~20 trigger hit/miss tracking,")
print(f"  some anchors may never reach MIN_ANCHOR_ATTEMPTS={MIN_ANCHOR_ATTEMPTS}")
print(f"")
print(f"  With 2 STRONG anchors out of 12, the state-driven phase logic sees:")
print(f"    strong_count = 2 >= 1  -> passes STRONG threshold")
print(f"    But markov_sparsity may still be >= 0.9 -> stays in WARMUP")

# State-driven phase simulation
print(f"\n--- State-Driven Phase Simulation ---")
print(f"  After P3 with 12 anchors, 2 strong:")
print(f"  _get_prefetch_phase():")
print(f"    anchor_count=12 > 0 -> not COLD_START")
print(f"    strong_count=2 > 0 AND markov_sparsity=? -> if sparsity < 0.9: STEADY_STATE")
print(f"  _get_calibration_phase():")
print(f"    gate_outcomes=? -> if >= 20 AND strong_count >= 1 AND sparsity < 0.9: steady")
print(f"")
print(f"  KEY INSIGHT: The old query-count-based phases used:")
print(f"    COLD: Q1-{COLD_START_QUERIES}, WARMUP=Q{COLD_START_QUERIES+1}-{WARMUP_QUERIES}, STEADY=Q{WARMUP_QUERIES+1}+")
print(f"  State-driven phases may transition EARLIER or LATER depending on anchor maturity.")

# Phase transition comparison
print(f"\n--- Phase Transition Comparison ---")
print(f"  Old (query-count): COLD=Q1-{COLD_START_QUERIES}, WARMUP=Q{COLD_START_QUERIES+1}-{WARMUP_QUERIES}, STEADY=Q{WARMUP_QUERIES+1}+")
print(f"  New (state-driven): depends on anchor_count, strong_count, sparsity, gate_outcomes")
print(f"")
print(f"  For QReCC with 500 queries across 65 sessions:")
print(f"    Old: COLD for first {COLD_START_QUERIES} queries, WARMUP until Q{WARMUP_QUERIES}, then STEADY")
print(f"    New: COLD until first anchor forms, WARMUP until strong_count>=1 AND sparsity<0.9")
print(f"")
print(f"  PROBLEM: If anchors form but never reach STRONG, the system stays in WARMUP")
print(f"  WARMUP has higher exploration noise (0.15 vs 0.05 in STEADY)")
print(f"  This means more random prefetch -> lower quality")

# Now check: what would make anchors reach STRONG?
print(f"\n--- What Would Make Anchors STRONG? ---")
print(f"  Need: attempts >= {MIN_ANCHOR_ATTEMPTS} AND hit_rate > {STRONG_ANCHOR_HIT_RATE}")
print(f"  Or: attempts >= 50 AND hit_rate >= 0.40")
print(f"")
print(f"  In 500 queries with 12 anchors:")
print(f"    Each anchor is 'matched' when a query falls in its cluster")
print(f"    If anchor is matched ~40 times and gate accepts ~60%:")
print(f"      hits ~= 24, misses ~= 16, attempts = 40")
print(f"      hit_rate = 24/40 = 0.60 > {STRONG_ANCHOR_HIT_RATE} -> STRONG")
print(f"")
print(f"  But if gate is conservative (threshold=0.90):")
print(f"      hits ~= 8, misses ~= 32, attempts = 40")
print(f"      hit_rate = 8/40 = 0.20 < {STRONG_ANCHOR_HIT_RATE} -> WEAK")
print(f"")
print(f"  The gate threshold of 0.90 is HIGH -> fewer gate acceptances -> fewer hits")
print(f"  This means anchors accumulate more misses than hits -> stay WEAK")
print(f"  This is BY DESIGN: conservative gate = fewer cloud calls = more local")
print(f"  But it also means fewer anchor reinforcements -> slower anchor maturation")

# Alternative approaches for state-driven phases
print(f"\n--- Alternative State-Driven Signals ---")
print(f"  Problem: anchor_type depends on hit_rate which depends on gate acceptance")
print(f"  This creates a circular dependency:")
print(f"    Gate threshold -> fewer acceptances -> fewer hits -> anchors stay WEAK")
print(f"    -> state-driven stays in WARMUP -> higher noise -> lower quality")
print(f"")
print(f"  Option A: Use anchor COUNT instead of anchor TYPE for phase transitions")
print(f"    COLD: anchor_count == 0")
print(f"    WARMUP: anchor_count > 0 AND anchor_count < threshold (e.g., 5)")
print(f"    STEADY: anchor_count >= threshold")
print(f"    Pro: Simple, no circular dependency")
print(f"    Con: Doesn't distinguish between mature and immature anchors")
print(f"")
print(f"  Option B: Use fill_rate (T2 occupancy) instead of anchor type")
print(f"    COLD: fill_rate < 0.1")
print(f"    WARMUP: fill_rate < 0.5")
print(f"    STEADY: fill_rate >= 0.5")
print(f"    Pro: Directly measures T2 maturity, no circular dependency")
print(f"    Con: Fill rate depends on T2 capacity, which varies by workload")
print(f"")
print(f"  Option C: Use gate_outcomes alone for calibration, anchor_count for prefetch")
print(f"    Prefetch phase: COLD if anchor_count==0, WARMUP if anchor_count<5, STEADY otherwise")
print(f"    Calibration phase: cold if gate_outcomes<5, warmup if gate_outcomes<20, steady otherwise")
print(f"    Pro: Decouples the two phase systems, no circular dependency")
print(f"    Con: Doesn't use anchor quality signal")
print(f"")
print(f"  Option D: Lower MIN_ANCHOR_ATTEMPTS to 10")
print(f"    Allows anchors to classify as MEDIUM/STRONG sooner")
print(f"    Pro: Simple change, preserves anchor type semantics")
print(f"    Con: May classify noisy anchors as MEDIUM too early")
print(f"")
print(f"  RECOMMENDATION: Option C (decouple phases)")
print(f"    - Prefetch phase: anchor_count-based (no circular dependency)")
print(f"    - Calibration phase: gate_outcomes-based (already decoupled)")
print(f"    - This matches the original query-count logic but is data-driven")