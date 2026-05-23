"""
Quick diagnostic: replay the 11 problematic queries and log their
best_local_similarity and gate diagnostics.

Strategy: Run a single-pass benchmark with per-query logging enabled,
then extract the 11 query IDs.
"""
import json
import sys
import os
import numpy as np

# The 11 queries that consensus served from cloud but decoupled served locally
PROBLEM_QUERIES = [
    "QReCC-6-3", "QReCC-8-4", "QReCC-11-1", "QReCC-18-6",
    "QReCC-21-3", "QReCC-23-8", "QReCC-33-7", "QReCC-46-1",
    "QReCC-53-2", "QReCC-57-1", "QReCC-63-7",
]

# Patch gate threshold BEFORE any other src imports
from src.config import config
config.GATE_THRESHOLD = 0.90

from src.hybrid_vdb import HybridVDB

# Initialize system
print("Initializing system...")
vdb = HybridVDB(test_mode="full")

# Load manifest
manifest = []
with open("benchmark/workloads/qrecc/session_manifest_medium.jsonl") as f:
    for line in f:
        if line.strip():
            manifest.append(json.loads(line))

# Find the 11 queries in the manifest
problem_entries = []
for entry in manifest:
    qid = f"QReCC-{entry.get('conversation_id', '')}-{entry.get('turn', '')}"
    if qid in PROBLEM_QUERIES:
        problem_entries.append(entry)

print(f"Found {len(problem_entries)} of 11 problem queries in manifest")

# Run a few warmup queries to get the system into a similar state
# (we need anchors to form, T2 to fill, etc.)
# Run ALL 500 queries to get to P3-equivalent state
print("Running warmup queries (all 500)...")
for i, entry in enumerate(manifest):
    qid = f"QReCC-{entry.get('conversation_id', '')}-{entry.get('turn', '')}"
    query_text = entry.get("query", "")
    if not query_text:
        continue
    result = vdb.search(query_text, k=5)

    # Log problem queries
    if qid in PROBLEM_QUERIES:
        bls = result.get("best_local_similarity", 0.0)
        gs = result.get("gate_signal", 0.0)
        gt = result.get("gate_threshold", 0.0)
        gbc = result.get("gate_best_cosine", 0.0)
        gbbn = result.get("gate_best_bm25_norm", 0.0)
        src = result.get("source", "unknown")
        qf = result.get("quality_floor_reject", False)
        print(f"  {qid}: best_local_sim={bls:.4f} gate_signal={gs:.4f} "
              f"gate_thresh={gt:.4f} gate_best_cos={gbc:.4f} "
              f"bm25_norm={gbbn:.4f} source={src} floor_reject={qf}")

print("\nDone.")
