"""
Create session-ordered manifest for NFCorpus using k-means clustering.

NFCorpus (3633 docs, 323 queries) has moderate topic spread — ideal for
validating that the decoupled admission threshold (0.85) lets diverse
vectors into Tier 2, unlike TREC-COVID where extreme homogeneity
causes 245/245 neighborhood skips even at 0.85.

Sessions are created by:
1. Embedding all queries with e5-base-v2
2. K-means clustering into ~15 sessions
3. Ordering queries within each session by similarity to session centroid

Usage:
  python scripts/create_nfcorpus_session_manifest.py

Based on: TREC CAsT session evaluation methodology [Dalton et al., 2019-2022]
"""

import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

PROJECT_ROOT = Path(__file__).parent.parent
WORKLOAD_DIR = PROJECT_ROOT / "benchmark" / "workloads" / "beir" / "nfcorpus"
OUTPUT_PATH = WORKLOAD_DIR / "session_manifest.jsonl"

NUM_SESSIONS = 15  # ~21 queries per session on average
EMBEDDING_MODEL = "intfloat/e5-base-v2"


def main():
    print("=" * 70)
    print("CREATING NFCORPUS SESSION MANIFEST")
    print("=" * 70)

    # Load queries
    manifest_path = WORKLOAD_DIR / "queries_manifest.jsonl"
    queries = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            queries.append(json.loads(line))

    print(f"[1/4] Loaded {len(queries)} queries")

    # Embed queries
    print(f"[2/4] Embedding queries with {EMBEDDING_MODEL}...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    query_texts = [q["payload"] for q in queries]
    embeddings = model.encode(
        [f"query: {t}" for t in query_texts],
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    embeddings = np.array(embeddings, dtype="float32")
    print(f"  Embeddings shape: {embeddings.shape}")

    # K-means clustering
    print(f"[3/4] Clustering into {NUM_SESSIONS} sessions...")
    kmeans = KMeans(n_clusters=NUM_SESSIONS, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    # Build sessions
    sessions = {}
    for i, label in enumerate(labels):
        if label not in sessions:
            sessions[label] = []
        sessions[label].append(i)

    # Name sessions by dominant topic
    session_entries = []
    for label in sorted(sessions.keys()):
        indices = sessions[label]
        session_queries = [queries[i] for i in indices]
        session_embeddings = embeddings[indices]

        # Compute centroid
        centroid = np.mean(session_embeddings, axis=0)
        centroid = centroid / np.linalg.norm(centroid)

        # Order by similarity to centroid (most representative first)
        sims = [float(np.dot(session_embeddings[j], centroid)) for j in range(len(indices))]
        order = sorted(range(len(indices)), key=lambda j: -sims[j])

        # Generate session ID from first query topic
        first_query = session_queries[order[0]]
        topic_snippet = first_query["payload"][:40].replace(" ", "_").lower()
        session_id = f"nfcorpus_s{label:02d}_{topic_snippet}"

        for turn, orig_order in enumerate(order):
            q = session_queries[orig_order]
            sim = sims[orig_order]
            entry = {
                "query_id": q["query_id"],
                "payload": q["payload"],
                "modality": q.get("modality", "text"),
                "expected_ids": q.get("expected_ids", []),
                "query_type": q.get("query_type", "beir"),
                "metadata": {
                    **q.get("metadata", {}),
                    "session_id": session_id,
                    "turn_id": turn + 1,
                    "total_turns": len(indices),
                    "centroid_similarity": round(sim, 4),
                    "order_index": turn,
                },
            }
            session_entries.append(entry)

    # Write output
    print(f"[4/4] Writing {len(session_entries)} entries to {OUTPUT_PATH}...")
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for entry in session_entries:
            f.write(json.dumps(entry) + "\n")

    session_ids = set(e["metadata"]["session_id"] for e in session_entries)
    print(f"\nCreated {len(session_entries)} queries in {len(session_ids)} sessions")
    print(f"Average queries per session: {len(session_entries) / len(session_ids):.1f}")
    print(f"Saved to: {OUTPUT_PATH}")
    print("=" * 70)
    print("SESSION MANIFEST COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()