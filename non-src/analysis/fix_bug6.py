"""Fix Bug 6: Replace parallel T1/T2 search with sequential in hybrid_router.py"""
import re

with open('src/hybrid_router.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Find start and end of the old parallel block
start_idx = None
end_idx = None
for i, line in enumerate(lines):
    if 'Searching TIER 1 + TIER 2 in parallel' in line:
        start_idx = i
    if 'parallel_search_latency_ms' in line:
        end_idx = i

print(f"Found block: lines {start_idx+1} to {end_idx+1}")
# Skip printing lines with emoji encoding issues

# Replace with just the result lines (sequential search already added above)
new_lines = [
    '        result["tier1_results"] = len(tier1_ids)\n',
    '        result["tier2_results"] = len(tier2_ids)\n',
    '        result["local_search_latency_ms"] = total_local_latency\n',
]

lines[start_idx:end_idx+1] = new_lines

with open('src/hybrid_router.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print("Bug 6 fix applied: parallel search replaced with sequential")