"""Measure turn-to-turn cosine similarity in QReCC sessions.

Answers: Is Turn N+1 similar to Turn N? This determines whether
current-query prefetch is viable or whether we need learned trajectory weights.
"""
import json
import numpy as np
from collections import defaultdict
from sentence_transformers import SentenceTransformer

MANIFEST = "benchmark/workloads/qrecc/session_manifest_medium.jsonl"

# Load manifest grouped by session
sessions = defaultdict(list)
with open(MANIFEST) as f:
    for line in f:
        entry = json.loads(line)
        sid = entry["metadata"]["session_id"]
        sessions[sid].append(entry)

# Load embedding model
model = SentenceTransformer("intfloat/e5-base-v2")

# Compute turn-to-turn cosine similarity within sessions
continuities = []
per_session = {}

for sid, turns in sorted(sessions.items()):
    turns_sorted = sorted(turns, key=lambda x: x["metadata"]["order_index"])
    if len(turns_sorted) < 2:
        continue

    texts = [t["payload"] for t in turns_sorted]
    embeddings = model.encode(texts, normalize_embeddings=True)

    session_sims = []
    for i in range(len(embeddings) - 1):
        sim = float(np.dot(embeddings[i], embeddings[i + 1]))
        continuities.append(sim)
        session_sims.append(sim)

    per_session[sid] = {
        "mean": float(np.mean(session_sims)),
        "min": float(np.min(session_sims)),
        "max": float(np.max(session_sims)),
        "n_turns": len(turns_sorted),
    }

continuities = np.array(continuities)
print("=" * 70)
print("TURN-TO-TURN COSINE SIMILARITY (QReCC medium, 500 queries)")
print("=" * 70)
print(f"Sessions: {len(per_session)}")
print(f"Turn pairs: {len(continuities)}")
print(f"Mean:   {continuities.mean():.4f}")
print(f"Median: {np.median(continuities):.4f}")
print(f"Std:    {continuities.std():.4f}")
print(f"Min:    {continuities.min():.4f}")
print(f"Max:    {continuities.max():.4f}")
print(f"P25:    {np.percentile(continuities, 25):.4f}")
print(f"P75:    {np.percentile(continuities, 75):.4f}")
print(f"P90:    {np.percentile(continuities, 90):.4f}")
print()

# Distribution buckets
print("Distribution:")
for threshold in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]:
    pct = (continuities >= threshold).mean() * 100
    print(f"  >= {threshold:.2f}: {pct:.1f}%")

print()
print("Top 10 highest-mean sessions:")
for sid, stats in sorted(per_session.items(), key=lambda x: -x[1]["mean"])[:10]:
    print(f"  {sid}: mean={stats['mean']:.4f}, min={stats['min']:.4f}, max={stats['max']:.4f}, turns={stats['n_turns']}")

print()
print("Bottom 10 lowest-mean sessions:")
for sid, stats in sorted(per_session.items(), key=lambda x: x[1]["mean"])[:10]:
    print(f"  {sid}: mean={stats['mean']:.4f}, min={stats['min']:.4f}, max={stats['max']:.4f}, turns={stats['n_turns']}")

# Also compute: optimal trajectory weight
# For each pair, find w that minimizes ||w*centroid + (1-w)*q_n - q_{n+1}||
# centroid = mean of all queries in session so far (up to turn n)
print()
print("=" * 70)
print("OPTIMAL TRAJECTORY WEIGHT ANALYSIS")
print("=" * 70)

optimal_weights = []
for sid, turns in sorted(sessions.items()):
    turns_sorted = sorted(turns, key=lambda x: x["metadata"]["order_index"])
    if len(turns_sorted) < 3:
        continue

    texts = [t["payload"] for t in turns_sorted]
    embeddings = model.encode(texts, normalize_embeddings=True)

    # Running centroid (mean of queries 0..n)
    running_centroid = embeddings[0].copy()
    count = 1

    for i in range(1, len(embeddings) - 1):
        # Update centroid to include query i
        running_centroid = (running_centroid * count + embeddings[i]) / (count + 1)
        count += 1
        # Normalize
        norm = np.linalg.norm(running_centroid)
        if norm > 0:
            running_centroid = running_centroid / norm

        # Find optimal w: minimize ||w*centroid + (1-w)*q_i - q_{i+1}||
        # This is a 1D optimization: pred = w*C + (1-w)*Q_i
        # Error = pred - Q_{i+1}
        # ||error||^2 = ||w*C + (1-w)*Q_i - Q_{i+1}||^2
        # d/dw = 0 => w = dot(Q_{i+1} - Q_i, C - Q_i) / ||C - Q_i||^2
        diff_target = embeddings[i + 1] - embeddings[i]
        diff_centroid = running_centroid - embeddings[i]
        denom = np.dot(diff_centroid, diff_centroid)
        if abs(denom) > 1e-10:
            w_opt = np.dot(diff_target, diff_centroid) / denom
            # Clamp to [0, 1] — negative or >1 means extrapolation
            w_opt = max(0.0, min(1.0, w_opt))
            optimal_weights.append(w_opt)

optimal_weights = np.array(optimal_weights)
print(f"Optimal trajectory weight (w in pred = w*centroid + (1-w)*current):")
print(f"  Mean:   {optimal_weights.mean():.4f}")
print(f"  Median: {np.median(optimal_weights):.4f}")
print(f"  Std:    {optimal_weights.std():.4f}")
print(f"  P25:    {np.percentile(optimal_weights, 25):.4f}")
print(f"  P75:    {np.percentile(optimal_weights, 75):.4f}")
print()
print("Distribution of optimal w:")
for threshold in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
    pct = (optimal_weights <= threshold).mean() * 100
    print(f"  w <= {threshold:.1f}: {pct:.1f}%")

print()
print(f"Current system uses w=0.9 (90% centroid, 10% current query)")
print(f"Optimal w from data: {optimal_weights.mean():.4f}")
print(f"DIAGNOSIS:")
if continuities.mean() > 0.70:
    print("  Continuity HIGH (>0.70): Current-query prefetch viable.")
elif continuities.mean() > 0.55:
    print("  Continuity MODERATE (0.55-0.70): Need learned trajectory weight.")
else:
    print("  Continuity LOW (<0.55): Prefetch fundamentally hard on this dataset.")