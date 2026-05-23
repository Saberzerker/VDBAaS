#!/usr/bin/env python3
"""
Finalize CAsT 2020 data: filter manifest to only include queries
whose relevant docs exist in our MARCO-only corpus.
"""
import json
from pathlib import Path

OUTPUT_DIR = Path("benchmark/workloads/cast2020")

# Load corpus doc IDs
corpus_ids = set()
with open(OUTPUT_DIR / "corpus.jsonl") as f:
    for line in f:
        doc = json.loads(line)
        corpus_ids.add(doc["_id"])

print(f"Corpus: {len(corpus_ids)} docs")

# Load manifest and filter
manifest = []
filtered = 0
sessions = set()
with open(OUTPUT_DIR / "session_manifest.jsonl") as f:
    for line in f:
        entry = json.loads(line)
        # Keep only queries where at least one expected doc is in our corpus
        found = [did for did in entry["expected_ids"] if did in corpus_ids]
        if entry["has_ground_truth"] and len(found) == 0:
            filtered += 1
            continue
        entry["expected_ids"] = found
        entry["has_ground_truth"] = len(found) > 0
        manifest.append(entry)
        sessions.add(entry["session_id"])

print(f"Filtered out: {filtered} queries (CAR-only relevant docs)")
print(f"Remaining queries: {len(manifest)} ({sum(1 for m in manifest if m['has_ground_truth'])} labeled)")
print(f"Sessions: {len(sessions)}")

# Save filtered manifest
manifest_path = OUTPUT_DIR / "session_manifest_filtered.jsonl"
with open(manifest_path, "w") as f:
    for entry in manifest:
        f.write(json.dumps(entry) + "\n")
print(f"Saved: {manifest_path}")

# Update metadata
metadata = {
    "name": "trec-cast-2020",
    "description": "TREC CAsT 2020 — Conversational passage retrieval (MARCO passages only, 24 CAR-only queries excluded)",
    "corpus_count": len(corpus_ids),
    "query_count": len(manifest),
    "labeled_query_count": sum(1 for m in manifest if m["has_ground_truth"]),
    "session_count": len(sessions),
    "avg_turns_per_session": len(manifest) / len(sessions),
    "embedding_model": "intfloat/e5-base-v2",
    "embedding_dim": 768,
    "note": "184/208 labeled queries have ground truth in MARCO corpus. 24 queries with only CAR relevant docs are excluded.",
}
with open(OUTPUT_DIR / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print(f"Updated metadata: {OUTPUT_DIR / 'metadata.json'}")