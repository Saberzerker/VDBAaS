"""Create a medium-sized manifest (~500 queries) preserving session structure."""
import json
from collections import defaultdict

MANIFEST = "benchmark/workloads/qrecc/session_manifest.jsonl"
OUTPUT = "benchmark/workloads/qrecc/session_manifest_medium.jsonl"
TARGET = 500

sessions = defaultdict(list)
with open(MANIFEST) as f:
    for line in f:
        entry = json.loads(line)
        sid = entry["metadata"]["session_id"]
        sessions[sid].append(entry)

sorted_sids = sorted(sessions.keys())

total = 0
selected = []
for sid in sorted_sids:
    turns = sessions[sid]
    if total + len(turns) <= TARGET:
        selected.extend(turns)
        total += len(turns)
    else:
        break

labeled = sum(1 for e in selected if e["metadata"].get("has_ground_truth"))
unique_sessions = len(set(e["metadata"]["session_id"] for e in selected))

with open(OUTPUT, "w") as f:
    for entry in selected:
        f.write(json.dumps(entry) + "\n")

print(f"Sessions: {unique_sessions}")
print(f"Queries:  {len(selected)}")
print(f"Labeled:  {labeled}")
print(f"Written:  {OUTPUT}")