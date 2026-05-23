#!/usr/bin/env python3
"""Collect benchmark results into a single comparison table.

Reads results.json from all variant directories under benchmark/results/
and prints a formatted table of key metrics.

Usage:
    python scripts/collect_results.py                    # all results
    python scripts/collect_results.py --dataset nfcorpus  # single dataset
    python scripts/collect_results.py --csv               # CSV output
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "benchmark" / "results"

DATASETS = ["nfcorpus", "scifact", "trec-covid", "qrecc"]


def find_results(dataset: str | None = None) -> list[dict]:
    """Walk results dirs and collect summary metrics."""
    rows = []
    search_dirs = [RESULTS_DIR / d for d in DATASETS] if dataset is None else [RESULTS_DIR / dataset]

    for ds_dir in search_dirs:
        if not ds_dir.exists():
            continue
        ds_name = ds_dir.name
        # Walk: ds/full/variant/results.json
        for variant_dir in sorted(ds_dir.rglob("*")):
            rj = variant_dir / "results.json"
            if not rj.is_file():
                continue
            with open(rj, encoding="utf-8") as f:
                data = json.load(f)
            s = data.get("summary", {})
            variant = variant_dir.name
            rows.append({
                "dataset": ds_name,
                "variant": variant,
                "ndcg@5": s.get("mean_ndcg_at_k"),
                "mrr@5": s.get("mean_mrr_at_k"),
                "recall@5": s.get("mean_recall_at_k"),
                "avg_latency_ms": s.get("avg_latency"),
                "p50_latency_ms": s.get("p50_latency"),
                "local_hit_rate": s.get("local_hit_rate"),
                "cloud_hit_rate": s.get("tier3_hit_rate"),
                "labeled_queries": s.get("labeled_queries"),
            })
    return rows


def print_table(rows: list[dict], fmt: str = "text"):
    """Print results as formatted table or CSV."""
    if not rows:
        print("No results found.")
        return

    cols = ["dataset", "variant", "ndcg@5", "mrr@5", "recall@5",
            "avg_latency_ms", "local_hit_rate", "cloud_hit_rate"]

    if fmt == "csv":
        print(",".join(cols))
        for r in rows:
            print(",".join(str(r.get(c, "")) for c in cols))
        return

    # Text table
    widths = {c: max(len(str(r.get(c, ""))) for r in rows) for c in cols}
    widths = {c: max(widths[c], len(c)) for c in cols}

    header = " | ".join(c.rjust(widths[c]) for c in cols)
    sep = "-+-".join("-" * widths[c] for c in cols)
    print(header)
    print(sep)

    for r in rows:
        line = " | ".join(
            f"{r.get(c, ''):{'>' if isinstance(r.get(c), (int, float)) else '<'}{widths[c]}}"
            if r.get(c) is not None else " " * widths[c]
            for c in cols
        )
        print(line)


def main():
    parser = argparse.ArgumentParser(description="Collect benchmark results")
    parser.add_argument("--dataset", choices=DATASETS, default=None)
    parser.add_argument("--csv", action="store_true", help="Output as CSV")
    args = parser.parse_args()

    rows = find_results(args.dataset)
    print_table(rows, "csv" if args.csv else "text")


if __name__ == "__main__":
    main()
