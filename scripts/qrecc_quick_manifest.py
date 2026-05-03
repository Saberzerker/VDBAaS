"""
Create a subset of QReCC manifest for quick testing.
Takes first N conversations to keep runtime manageable.
"""
import json
from pathlib import Path

MANIFEST = Path(r"C:\Users\makar\new_vdb_testing\benchmark\workloads\qrecc\session_manifest.jsonl")
OUTPUT = Path(r"C:\Users\makar\new_vdb_testing\benchmark\workloads\qrecc\session_manifest_quick.jsonl")

N_CONVERSATIONS = 500  # ~3000 turns, ~10 min runtime

# Group by session_id
sessions = {}
for line in open(MANIFEST, encoding='utf-8'):
    entry = json.loads(line)
    sid = entry['metadata']['session_id']
    sessions.setdefault(sid, []).append(entry)

# Take first N conversations
selected = sorted(sessions.keys())[:N_CONVERSATIONS]
entries = []
for sid in selected:
    entries.extend(sorted(sessions[sid], key=lambda x: x['metadata']['turn_id']))

# Write
with open(OUTPUT, 'w', encoding='utf-8') as f:
    for entry in entries:
        f.write(json.dumps(entry) + '\n')

print(f"Selected {N_CONVERSATIONS} conversations, {len(entries)} turns")
print(f"Written to {OUTPUT}")

# Stats
has_gt = sum(1 for e in entries if e['metadata']['has_ground_truth'])
print(f"Turns with ground truth: {has_gt}/{len(entries)}")