"""Prepare a minimal BEIR workload bundle from Hugging Face datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def _combine_text(title: str, text: str) -> str:
    title = title.strip()
    text = text.strip()
    return f"{title}. {text}".strip() if title else text


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a BEIR workload bundle from Hugging Face.")
    parser.add_argument("--dataset-id", default="BeIR/scifact")
    parser.add_argument("--qrels-id", default="BeIR/scifact-qrels")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--qrels-split", default="test")
    parser.add_argument("--limit-corpus", type=int)
    parser.add_argument("--limit-queries", type=int)
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PREPARING BEIR WORKLOAD")
    print("=" * 70)
    print(f"Dataset:    {args.dataset_id}")
    print(f"Qrels:      {args.qrels_id} ({args.qrels_split})")
    print(f"Output dir: {output_dir}")
    print("=" * 70)

    print("\n[1/4] Loading corpus...")
    corpus = load_dataset(args.dataset_id, "corpus", split="corpus")
    if args.limit_corpus is not None:
        corpus = corpus.select(range(min(args.limit_corpus, len(corpus))))
    corpus_ids = [str(item["_id"]) for item in corpus]
    corpus_id_set = set(corpus_ids)
    print(f"Loaded {len(corpus_ids):,} corpus documents")

    print("\n[2/4] Loading qrels...")
    qrels = load_dataset(args.qrels_id, split=args.qrels_split)
    relevance: dict[str, list[tuple[str, float]]] = {}
    for row in qrels:
        query_id = str(row["query-id"])
        doc_id = str(row["corpus-id"])
        if doc_id not in corpus_id_set:
            continue
        score = float(row.get("score", 1) or 1)
        relevance.setdefault(query_id, []).append((doc_id, score))
    print(f"Loaded relevance labels for {len(relevance):,} queries")

    print("\n[3/4] Loading queries...")
    queries = load_dataset(args.dataset_id, "queries", split="queries")
    filtered_queries = [item for item in queries if str(item["_id"]) in relevance]
    if args.limit_queries is not None:
        filtered_queries = filtered_queries[: min(args.limit_queries, len(filtered_queries))]
    print(f"Prepared {len(filtered_queries):,} labeled queries")

    print("\n[4/4] Writing workload files...")
    corpus_path = output_dir / "corpus.jsonl"
    with corpus_path.open("w", encoding="utf-8") as handle:
        for item in corpus:
            doc_id = str(item["_id"])
            title = str(item.get("title", ""))
            text = str(item.get("text", ""))
            handle.write(
                json.dumps(
                    {
                        "doc_id": doc_id,
                        "text": _combine_text(title, text),
                        "title": title,
                        "source": args.dataset_id,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    manifest_path = output_dir / "queries_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for item in filtered_queries:
            query_id = str(item["_id"])
            payload = str(item.get("text", "")).strip()
            expected_ids = [
                doc_id
                for doc_id, _score in sorted(
                    relevance[query_id], key=lambda pair: pair[1], reverse=True
                )
            ]
            handle.write(
                json.dumps(
                    {
                        "query_id": query_id,
                        "payload": payload,
                        "modality": "text",
                        "expected_ids": expected_ids,
                        "query_type": "beir",
                        "metadata": {
                            "dataset": args.dataset_id,
                            "qrels_split": args.qrels_split,
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    metadata = {
        "dataset_id": args.dataset_id,
        "qrels_id": args.qrels_id,
        "qrels_split": args.qrels_split,
        "corpus_count": len(corpus_ids),
        "query_count": len(filtered_queries),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("WORKLOAD READY")
    print("=" * 70)
    print(f"Corpus:   {corpus_path}")
    print(f"Queries:  {manifest_path}")
    print(f"Metadata: {output_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
