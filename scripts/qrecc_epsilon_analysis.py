"""Analyze QReCC query-space geometry to understand epsilon.

Key question: what are within-conversation query distances vs
between-conversation query distances? This determines the right epsilon.
"""
import json
import numpy as np
from sentence_transformers import SentenceTransformer

# Load manifest
manifest_path = r"C:\Users\makar\new_vdb_testing\benchmark\workloads\qrecc\session_manifest_quick.jsonl"
entries = [json.loads(l) for l in open(manifest_path, encoding='utf-8')]

# Group by session
sessions = {}
for e in entries:
    sid = e['metadata']['session_id']
    sessions.setdefault(sid, []).append(e)

print(f"Total sessions: {len(sessions)}")
print(f"Total entries: {len(entries)}")

# Load model and compute embeddings for a sample
model = SentenceTransformer("intfloat/e5-base-v2")

# Sample 100 sessions for distance analysis
sample_sessions = list(sessions.keys())[:100]
within_dists = []  # distances between queries in same session
across_dists = []  # distances between queries in different sessions

session_embeddings = {}
for sid in sample_sessions:
    turns = sessions[sid]
    texts = [f"query: {t['payload']}" for t in turns]
    embs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    session_embeddings[sid] = embs

    # Within-session pairwise distances
    for i in range(len(embs)):
        for j in range(i+1, len(embs)):
            dist = 1.0 - np.dot(embs[i], embs[j])
            within_dists.append(dist)

# Across-session distances (sample 500 pairs)
np.random.seed(42)
sids = list(session_embeddings.keys())
for _ in range(500):
    i, j = np.random.choice(len(sids), 2, replace=False)
    si, sj = sids[i], sids[j]
    ei = session_embeddings[si][0]  # first turn
    ej = session_embeddings[sj][0]  # first turn
    dist = 1.0 - np.dot(ei, ej)
    across_dists.append(dist)

within_dists = np.array(within_dists)
across_dists = np.array(across_dists)

print(f"\n=== QReCC Query-Space Geometry ===")
print(f"Within-session distances (same conversation):")
print(f"  Count: {len(within_dists)}")
print(f"  Mean: {within_dists.mean():.4f}")
print(f"  P25: {np.percentile(within_dists, 25):.4f}")
print(f"  P50: {np.percentile(within_dists, 50):.4f}")
print(f"  P75: {np.percentile(within_dists, 75):.4f}")
print(f"  P90: {np.percentile(within_dists, 90):.4f}")
print(f"  Max: {within_dists.max():.4f}")

print(f"\nAcross-session distances (different conversations):")
print(f"  Count: {len(across_dists)}")
print(f"  Mean: {across_dists.mean():.4f}")
print(f"  P25: {np.percentile(across_dists, 25):.4f}")
print(f"  P50: {np.percentile(across_dists, 50):.4f}")
print(f"  P75: {np.percentile(across_dists, 75):.4f}")
print(f"  P90: {np.percentile(across_dists, 90):.4f}")

# What epsilon should be for topic-specific anchors
# We want: within-session queries absorbed (dist < epsilon)
# We don't want: across-session queries absorbed (dist > epsilon)
# Ideal: epsilon between P75 within and P25 across
p75_within = np.percentile(within_dists, 75)
p25_across = np.percentile(across_dists, 25)
p50_within = np.percentile(within_dists, 50)
print(f"\n=== Recommended Epsilon ===")
print(f"P75 within-session: {p75_within:.4f}")
print(f"P25 across-session: {p25_across:.4f}")
print(f"P50 within-session: {p50_within:.4f}")
print(f"Gap (P25 across - P75 within): {p25_across - p75_within:.4f}")
print(f"Current epsilon (T1 p75): 0.2316")
print(f"Recommended epsilon: {p75_within:.4f} (P75 within-session)")