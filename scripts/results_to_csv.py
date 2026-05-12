#!/usr/bin/env python3
"""Post-process benchmark results: sweep JSON files → master CSV.

Usage:
    python scripts/results_to_csv.py                          # all results
    python scripts/results_to_csv.py --phase pre_step7        # pre-step7 only
    python scripts/results_to_csv.py --phase post_step7       # post-step7 only

Output: benchmark/results/{phase}_master.csv
"""

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "benchmark" / "results"


def extract_summary(json_path: Path) -> dict | None:
    """Extract benchmark summary from a result JSON file."""
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        print(f"  SKIP {json_path.name}: {e}")
        return None

    config = data.get("config", {})
    summary = data.get("summary", {})

    # If no summary, try to compute from per_query
    if not summary and "per_query" in data:
        per_query = data["per_query"]
        if per_query:
            # Compute from per-query data
            ndcg_values = [q.get("ndcg_at_k", 0) for q in per_query if "ndcg_at_k" in q]
            latency_values = [q.get("latency_ms", 0) for q in per_query if "latency_ms" in q]
            summary = {
                "mean_ndcg_at_k": sum(ndcg_values) / len(ndcg_values) if ndcg_values else 0,
                "avg_latency_ms": sum(latency_values) / len(latency_values) if latency_values else 0,
                "total_queries": len(per_query),
            }

    if not summary:
        print(f"  SKIP {json_path.name}: no summary or per_query data")
        return None

    row = {
        # Identity
        "phase": config.get("phase", "unknown"),
        "variant": config.get("variant", "unknown"),
        "dataset": config.get("dataset", json_path.stem.split("_")[0] if "_" in json_path.stem else "unknown"),
        "gate_threshold": config.get("gate_threshold_override", config.get("gate_threshold", 0.90)),
        "adaptive_gate": config.get("adaptive_gate", False),
        "per_anchor_threshold": config.get("per_anchor_threshold", False),
        "top_k": config.get("top_k", 5),
        "t1_percent": config.get("t1_percent", config.get("tier1_percent", 0.03)),
        "t2_percent": config.get("t2_percent", config.get("tier2_percent", 0.15)),

        # Quality
        "ndcg_at_k": summary.get("mean_ndcg_at_k", summary.get("ndcg", 0)),
        "ndcg_at_5": summary.get("mean_ndcg_at_5", 0),
        "ndcg_at_10": summary.get("mean_ndcg_at_10", 0),
        "mrr_at_10": summary.get("mean_mrr_at_10", summary.get("mrr", 0)),

        # Performance
        "avg_latency_ms": summary.get("avg_latency_ms", summary.get("latency_ms", 0)),
        "local_hit_rate_pct": summary.get("local_hit_rate_pct", summary.get("local_pct", 0)),
        "t1_hits": summary.get("t1_hits", 0),
        "t2_hits": summary.get("t2_hits", 0),
        "cloud_hits": summary.get("cloud_hits", 0),
        "total_queries": summary.get("total_queries", 0),

        # Anchor
        "anchor_count_final": summary.get("anchor_count_final", 0),
        "t2_fill_rate_final": summary.get("t2_fill_rate_final", 0),

        # Gate
        "gate_threshold_start": summary.get("gate_threshold_start", 0),
        "gate_threshold_end": summary.get("gate_threshold_end", 0),

        # Metadata
        "git_sha": config.get("git_sha", ""),
        "timestamp": config.get("timestamp", 0),
        "source_file": json_path.name,
    }

    return row


def process_phase(phase: str):
    """Process all result JSONs for a given phase."""
    phase_dir = RESULTS_DIR / phase
    if not phase_dir.exists():
        print(f"Directory not found: {phase_dir}")
        return

    rows = []
    json_files = list(phase_dir.rglob("*.json"))
    # Skip log files
    json_files = [f for f in json_files if "log" not in f.name.lower()]

    print(f"Processing {len(json_files)} JSON files in {phase}/...")
    for jf in sorted(json_files):
        row = extract_summary(jf)
        if row:
            row["phase"] = phase
            rows.append(row)

    if not rows:
        print("  No valid results found.")
        return

    # Write CSV
    import csv
    csv_path = RESULTS_DIR / f"{phase}_master.csv"
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"  Wrote {len(rows)} rows to {csv_path.name}")

    # Quick summary
    variants = set(r["variant"] for r in rows)
    datasets = set(r["dataset"] for r in rows)
    print(f"  Variants: {sorted(variants)}")
    print(f"  Datasets: {sorted(datasets)}")


def process_baselines():
    """Process baseline result JSONs (top-level results dir)."""
    rows = []
    for jf in sorted(RESULTS_DIR.glob("*.json")):
        if "sweep" in jf.name.lower() or "log" in jf.name.lower():
            continue
        row = extract_summary(jf)
        if row:
            row["phase"] = "baselines"
            rows.append(row)

    # Also check per-variant subdirectories
    for variant_dir in RESULTS_DIR.iterdir():
        if variant_dir.is_dir() and variant_dir.name not in ("pre_step7", "post_step7", "sweep"):
            for jf in variant_dir.rglob("results.json"):
                row = extract_summary(jf)
                if row:
                    row["phase"] = "baselines"
                    rows.append(row)

    if rows:
        import csv
        csv_path = RESULTS_DIR / "baselines_master.csv"
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote {len(rows)} baseline rows to {csv_path.name}")


def main():
    parser = argparse.ArgumentParser(description="Convert benchmark results to CSV")
    parser.add_argument(
        "--phase", choices=["pre_step7", "post_step7", "baselines", "all"],
        default="all",
        help="Which phase to process",
    )
    args = parser.parse_args()

    if args.phase in ("baselines", "all"):
        process_baselines()
    if args.phase in ("pre_step7", "all"):
        process_phase("pre_step7")
    if args.phase in ("post_step7", "all"):
        process_phase("post_step7")


if __name__ == "__main__":
    main()
