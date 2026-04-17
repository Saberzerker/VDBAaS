"""
Prepare an ordered TREC CAsT-style workload bundle.

This script now supports:
- loading topics/qrels directly from Hugging Face dataset repo files
- using a caller-provided corpus JSONL

It intentionally does not try to recreate the deprecated HF `test_collection_sample`
builder behavior, because that path depends on large external corpora and unsupported
dataset scripts.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download


def _split_session_turn(query_id: str) -> tuple[str, int]:
    text = str(query_id)
    if "_" not in text:
        return text, 0
    session_id, turn_text = text.rsplit("_", 1)
    try:
        return session_id, int(turn_text)
    except ValueError:
        return session_id, 0


def _build_payload(history: list[str], query: str, mode: str) -> str:
    query = str(query).strip()
    history = [str(turn).strip() for turn in history if str(turn).strip()]

    if mode == "current" or not history:
        return query

    history_text = " ".join(history)
    return f"Conversation so far: {history_text}\nCurrent turn: {query}".strip()


def _repo_file(repo_id: str, filename: str) -> Path:
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=filename,
        )
    )


def _load_topics(repo_id: str, filename: str) -> list[dict[str, object]]:
    path = _repo_file(repo_id, filename)
    rows: list[dict[str, object]] = []
    conversations: dict[str, list[str]] = defaultdict(list)

    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for qid, query in reader:
            session_id, _turn_id = _split_session_turn(qid)
            conversations[session_id].append(str(query))

    for session_id, queries in conversations.items():
        for idx, query in enumerate(queries, start=1):
            rows.append(
                {
                    "qid": f"{session_id}_{idx}",
                    "history": queries[: idx - 1],
                    "query": query,
                }
            )
    return rows


def _load_qrels(repo_id: str, filename: str) -> list[dict[str, object]]:
    path = _repo_file(repo_id, filename)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter=" ")
        for row in reader:
            if not row:
                continue
            qid = str(row[0])
            docno = str(row[2])
            relevance = str(row[3])
            grouped[qid].append({"docno": docno, "relevance": relevance})

    return [{"qid": qid, "qrels": qrels} for qid, qrels in grouped.items()]


def _load_corpus_jsonl(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            doc_id = record.get("doc_id") or record.get("_id")
            text = record.get("text")
            if doc_id is None or text is None:
                raise ValueError(
                    f"Corpus record on line {line_number} must contain doc_id/_id and text."
                )
            records.append(
                {
                    "docno": str(doc_id),
                    "text": str(text).strip(),
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare an ordered TREC CAsT-style session workload."
    )
    parser.add_argument(
        "--dataset-id",
        default="uva-irlab/trec-cast-2019-multi-turn",
        help="HF dataset repo with topics/qrels files.",
    )
    parser.add_argument(
        "--collection-config",
        default="test_collection_sample",
        help="Retained for metadata only. Deprecated dataset-script collection configs are not executed.",
    )
    parser.add_argument("--topics-config", default="topics")
    parser.add_argument("--qrels-config", default="qrels")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--corpus-jsonl",
        type=str,
        help="Required local corpus JSONL with doc_id and text fields for TREC CAsT workloads.",
    )
    parser.add_argument(
        "--query-mode",
        choices=["current", "history_augmented"],
        default="history_augmented",
    )
    parser.add_argument("--limit-sessions", type=int)
    parser.add_argument("--max-turns-per-session", type=int)
    args = parser.parse_args()

    if not args.corpus_jsonl:
        raise ValueError(
            "TREC CAsT corpus preparation requires --corpus-jsonl. "
            "The old HF dataset-script collection configs are no longer supported by `datasets`, "
            "and this script will not silently synthesize a fake corpus."
        )

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_jsonl = Path(args.corpus_jsonl).expanduser().resolve()
    if not corpus_jsonl.exists():
        raise FileNotFoundError(f"Corpus JSONL not found: {corpus_jsonl}")

    topics_filename = (
        "cast2019_test_annotated_without_context.tsv"
        if args.topics_config == "topics"
        else "cast2019_test_annotated_with_context.tsv"
    )
    qrels_filename = "2019qrels.txt"

    print("=" * 70)
    print("PREPARING TREC CAsT-STYLE SESSION WORKLOAD")
    print("=" * 70)
    print(f"Dataset:           {args.dataset_id}")
    print(f"Collection config: {args.collection_config}")
    print(f"Topics config:     {args.topics_config}")
    print(f"Qrels config:      {args.qrels_config}")
    print(f"Output dir:        {output_dir}")
    print(f"Corpus JSONL:      {corpus_jsonl}")
    print(f"Query mode:        {args.query_mode}")
    print("=" * 70)

    print("\n[1/4] Loading corpus JSONL...")
    collection = _load_corpus_jsonl(corpus_jsonl)
    corpus_ids = [str(item["docno"]) for item in collection]
    corpus_id_set = set(corpus_ids)
    print(f"Loaded {len(corpus_ids):,} corpus passages")

    print("\n[2/4] Loading qrels...")
    qrels_rows = _load_qrels(args.dataset_id, qrels_filename)
    relevance: dict[str, list[tuple[str, float]]] = {}
    filtered_positive_labels = 0
    dropped_labels = 0
    for row in qrels_rows:
        query_id = str(row["qid"])
        for qrel in row.get("qrels", []):
            doc_id = str(qrel["docno"])
            score = float(qrel.get("relevance", 0) or 0)
            if score <= 0:
                continue
            if doc_id not in corpus_id_set:
                dropped_labels += 1
                continue
            filtered_positive_labels += 1
            relevance.setdefault(query_id, []).append((doc_id, score))
    print(f"Retained {filtered_positive_labels:,} positive qrels in provided corpus")
    print(f"Dropped {dropped_labels:,} positive qrels not present in provided corpus")

    print("\n[3/4] Loading ordered topics...")
    topics = _load_topics(args.dataset_id, topics_filename)
    ordered_topics = []
    kept_sessions: list[str] = []
    session_turn_counts: dict[str, int] = {}

    for item in topics:
        query_id = str(item["qid"])
        if query_id not in relevance:
            continue

        session_id, turn_id = _split_session_turn(query_id)
        if args.limit_sessions is not None and session_id not in kept_sessions:
            if len(kept_sessions) >= args.limit_sessions:
                continue
            kept_sessions.append(session_id)

        turn_count = session_turn_counts.get(session_id, 0)
        if args.max_turns_per_session is not None and turn_count >= args.max_turns_per_session:
            continue

        history = [str(turn) for turn in item.get("history", [])]
        query_text = str(item.get("query", "")).strip()
        payload = _build_payload(history, query_text, args.query_mode)
        if not payload:
            continue

        ordered_topics.append(
            {
                "query_id": query_id,
                "session_id": session_id,
                "turn_id": turn_id,
                "payload": payload,
                "history": history,
                "query": query_text,
            }
        )
        session_turn_counts[session_id] = turn_count + 1

    ordered_topics.sort(key=lambda item: (item["session_id"], item["turn_id"], item["query_id"]))
    print(f"Prepared {len(ordered_topics):,} ordered session turns")

    print("\n[4/4] Writing workload files...")
    corpus_path = output_dir / "corpus.jsonl"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for item in collection:
            handle.write(
                json.dumps(
                    {
                        "doc_id": str(item["docno"]),
                        "text": str(item.get("text", "")).strip(),
                        "title": "",
                        "source": args.dataset_id,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    manifest_path = output_dir / "queries_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for order_index, item in enumerate(ordered_topics, start=1):
            expected_ids = [
                doc_id
                for doc_id, _score in sorted(
                    relevance[item["query_id"]],
                    key=lambda pair: pair[1],
                    reverse=True,
                )
            ]
            handle.write(
                json.dumps(
                    {
                        "query_id": item["query_id"],
                        "payload": item["payload"],
                        "modality": "text",
                        "expected_ids": expected_ids,
                        "query_type": "trec_cast_session",
                        "session_id": item["session_id"],
                        "turn_id": item["turn_id"],
                        "trace_id": item["session_id"],
                        "order_index": order_index,
                        "metadata": {
                            "dataset": args.dataset_id,
                            "collection_config": args.collection_config,
                            "topics_config": args.topics_config,
                            "qrels_config": args.qrels_config,
                            "query_mode": args.query_mode,
                            "history_turns": len(item["history"]),
                            "raw_query": item["query"],
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    coverage = (
        filtered_positive_labels / (filtered_positive_labels + dropped_labels)
        if (filtered_positive_labels + dropped_labels)
        else 0.0
    )
    metadata = {
        "dataset_id": args.dataset_id,
        "collection_config": args.collection_config,
        "topics_config": args.topics_config,
        "qrels_config": args.qrels_config,
        "query_mode": args.query_mode,
        "corpus_count": len(corpus_ids),
        "query_count": len(ordered_topics),
        "session_count": len({item["session_id"] for item in ordered_topics}),
        "positive_qrels_in_sample": filtered_positive_labels,
        "positive_qrels_dropped": dropped_labels,
        "qrel_coverage_in_sample": coverage,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("WORKLOAD READY")
    print("=" * 70)
    print(f"Corpus:   {corpus_path}")
    print(f"Queries:  {manifest_path}")
    print(f"Metadata: {output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
