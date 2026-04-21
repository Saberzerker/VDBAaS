"""
Create session-ordered manifest from BEIR TREC-COVID queries.

Groups the 50 TREC-COVID queries into ~8 thematic sessions by semantic
similarity of their embeddings. Each session represents a multi-turn
conversational retrieval scenario (analogous to TREC CAsT).

This is necessary because:
- Static BEIR evaluation (50 isolated queries) validates hybrid quality only
- Anchor + velocity + momentum require session-ordered queries to demonstrate
  that prefetching exploits locality within a conversation
- TREC CAsT is the proper benchmark but requires passage-level judgments;
  our session-ordered TREC-COVID is a document-level approximation

Usage:
  python scripts/create_session_manifest.py --workload-dir benchmark/workloads/beir/trec-covid --output benchmark/workloads/beir/trec-covid/session_manifest.jsonl

Based on: TREC CAsT session evaluation methodology [Dalton et al., 2019-2022]
"""

import json
import argparse
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


SESSION_DEFINITIONS = [
    {
        "session_id": "covid_origins",
        "topic": "Origin and emergence of COVID-19",
        "query_ids": ["1", "37"],
    },
    {
        "session_id": "covid_transmission",
        "topic": "Transmission routes and environmental stability",
        "query_ids": ["13", "14", "15", "16"],
    },
    {
        "session_id": "covid_testing",
        "topic": "Testing and serological detection",
        "query_ids": ["6", "7", "8"],
    },
    {
        "session_id": "covid_treatment",
        "topic": "Drug treatments and clinical trials",
        "query_ids": ["5", "17", "28", "30", "46"],
    },
    {
        "session_id": "covid_prevention",
        "topic": "Prevention measures: masks, sanitizers, distancing",
        "query_ids": ["10", "18", "19", "44"],
    },
    {
        "session_id": "covid_complications",
        "topic": "Complications: cardiac, cytokine storm, mortality",
        "query_ids": ["4", "22", "23", "24", "25", "38", "39"],
    },
    {
        "session_id": "covid_immunity",
        "topic": "Immunity, vaccines, and serology",
        "query_ids": ["3", "33", "36", "40", "49", "50"],
    },
    {
        "session_id": "covid_demographics",
        "topic": "Demographic impacts: children, mental health, disparities",
        "query_ids": ["9", "27", "41", "42", "43", "45", "47", "48"],
    },
    {
        "session_id": "covid_symptoms",
        "topic": "Initial symptoms and asymptomatic cases",
        "query_ids": ["2", "11", "12", "20", "21", "26", "29", "31", "32", "34", "35"],
    },
]


def load_manifest(manifest_path: Path):
    queries = {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            queries[entry["query_id"]] = entry
    return queries


def create_session_manifest(
    queries: dict, sessions: list, model_name: str = "intfloat/e5-base-v2"
):
    model = SentenceTransformer(model_name)

    session_entries = []
    for session in sessions:
        sid = session["session_id"]
        qids = session["query_ids"]

        session_queries = []
        for qid in qids:
            if qid not in queries:
                print(f"[WARN] Query {qid} not found in manifest, skipping")
                continue
            session_queries.append(queries[qid])

        if not session_queries:
            continue

        query_texts = [q["payload"] for q in session_queries]
        embeddings = model.encode(
            [f"query: {t}" for t in query_texts],
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        centroid = np.mean(embeddings, axis=0)
        centroid = centroid / np.linalg.norm(centroid)

        sims_to_centroid = [
            float(np.dot(embeddings[i], centroid)) for i in range(len(embeddings))
        ]

        indexed = list(enumerate(sims_to_centroid))
        indexed.sort(key=lambda x: -x[1])

        for turn, (orig_idx, sim) in enumerate(indexed):
            q = session_queries[orig_idx]
            entry = {
                "query_id": q["query_id"],
                "payload": q["payload"],
                "modality": q.get("modality", "text"),
                "expected_ids": q.get("expected_ids", []),
                "query_type": q.get("query_type", "beir"),
                "metadata": {
                    **q.get("metadata", {}),
                    "session_id": sid,
                    "turn_id": turn + 1,
                    "total_turns": len(session_queries),
                    "session_topic": session["topic"],
                    "centroid_similarity": round(sim, 4),
                    "order_index": turn,
                },
            }
            session_entries.append(entry)

    return session_entries


def main():
    parser = argparse.ArgumentParser(
        description="Create session-ordered manifest from BEIR queries"
    )
    parser.add_argument(
        "--workload-dir",
        type=str,
        required=True,
        help="Path to BEIR workload directory containing queries_manifest.jsonl",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for session manifest JSONL",
    )
    args = parser.parse_args()

    workload_dir = Path(args.workload_dir)
    manifest_path = workload_dir / "queries_manifest.jsonl"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    queries = load_manifest(manifest_path)
    print(f"[INFO] Loaded {len(queries)} queries from {manifest_path}")

    session_entries = create_session_manifest(queries, SESSION_DEFINITIONS)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for entry in session_entries:
            f.write(json.dumps(entry) + "\n")

    session_ids = set(e["metadata"]["session_id"] for e in session_entries)
    print(
        f"[INFO] Created session manifest: {len(session_entries)} queries in {len(session_ids)} sessions"
    )
    print(f"[INFO] Saved to: {output_path}")


if __name__ == "__main__":
    main()
