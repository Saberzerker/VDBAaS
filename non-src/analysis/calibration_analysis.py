"""
Calibration Analysis: Do available routing signals predict retrieval quality?

Extracts per-query signals from benchmark CSVs and computes:
1. Correlation between each signal and per-query nDCG
2. Calibration curves: signal bins → mean nDCG
3. Disagreement analysis: when gate says "local" but quality is 0

Signals examined:
  - gate_signal: alpha * cosine + (1-alpha) * bm25_norm
  - gate_best_cosine: top-1 FAISS cosine similarity
  - gate_best_bm25_norm: normalized BM25 score
  - best_local_distance: FAISS L2 distance to top-1
  - best_local_similarity: cosine sim of top-1 local result
  - cosine_gap: top1 - top2 FAISS similarity (computed from distance)

Usage:
  python scripts/calibration_analysis.py [--csv PATH] [--output DIR]

Based on: Calibration methodology from vCache [ICLR 2026];
score-gap heuristic from our Phase 1 [The Reranking Tax, 2026].
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def cosine_dist_to_sim(dist: float) -> float:
    """Convert L2 distance to cosine similarity for normalized vectors.
    cos_sim = 1 - L2_dist^2 / 2
    """
    return 1.0 - (dist * dist) / 2.0


def load_csv(path: str) -> tuple[list[str], list[dict]]:
    """Load benchmark CSV, return (headers, rows)."""
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        headers = list(rows[0].keys()) if rows else []
    return headers, rows


def extract_signals(row: dict) -> dict | None:
    """Extract calibration signals from a single query row."""
    try:
        # Quality metric
        ndcg = float(row.get("ndcg_at_k", -1))
        if ndcg < 0:
            return None

        # Routing outcome
        source = row.get("source", "")
        served_locally = source in ("tier1_permanent", "tier2_dynamic")

        # Gate signals
        gate_signal = float(row.get("gate_signal", 0))
        gate_threshold = float(row.get("gate_threshold", 0))
        gate_cosine = float(row.get("gate_best_cosine", 0))
        gate_bm25_norm = float(row.get("gate_best_bm25_norm", 0))
        gate_bm25_raw = float(row.get("gate_best_bm25_raw", 0))

        # Local search signals
        local_sim = float(row.get("best_local_similarity", 0))
        local_dist = float(row.get("best_local_distance", 99))

        # Result set info
        tier1_hits = int(row.get("tier1_results", 0))
        tier2_hits = int(row.get("tier2_results", 0))
        total_local = tier1_hits + tier2_hits

        # Gate alpha
        alpha = float(row.get("gate_alpha", 0.7))

        # Computed: cosine gap proxy
        # We don't have top-2 directly, but we can use gate_signal vs gate_cosine
        # as a proxy for how much BM25 contributed vs pure cosine
        bm25_contribution = gate_signal - (alpha * gate_cosine)

        # Prediction
        prediction_hit = row.get("prediction_hit", "False") == "True"

        return {
            "ndcg": ndcg,
            "served_locally": served_locally,
            "source": source,
            "gate_signal": gate_signal,
            "gate_threshold": gate_threshold,
            "gate_cosine": gate_cosine,
            "gate_bm25_norm": gate_bm25_norm,
            "gate_bm25_raw": gate_bm25_raw,
            "local_sim": local_sim,
            "local_dist": local_dist,
            "tier1_hits": tier1_hits,
            "tier2_hits": tier2_hits,
            "total_local_hits": total_local,
            "bm25_contribution": bm25_contribution,
            "prediction_hit": prediction_hit,
            "gate_above_threshold": gate_signal >= gate_threshold,
        }
    except (ValueError, TypeError):
        return None


def compute_correlations(signals: list[dict]) -> dict:
    """Compute Pearson correlation between each signal and nDCG."""
    if not signals:
        return {}

    ndcgs = np.array([s["ndcg"] for s in signals])
    signal_names = [
        "gate_signal", "gate_cosine", "gate_bm25_norm", "gate_bm25_raw",
        "local_sim", "local_dist", "total_local_hits", "bm25_contribution",
    ]

    results = {}
    for name in signal_names:
        vals = np.array([s[name] for s in signals])
        # Pearson correlation
        if np.std(vals) < 1e-10:
            results[name] = {"pearson_r": 0.0, "pearson_p": 1.0, "mean": float(np.mean(vals))}
            continue
        # Manual Pearson (avoid scipy dependency)
        n = len(vals)
        mean_x = np.mean(vals)
        mean_y = np.mean(ndcgs)
        cov = np.sum((vals - mean_x) * (ndcgs - mean_y)) / (n - 1)
        std_x = np.std(vals, ddof=1)
        std_y = np.std(ndcgs, ddof=1)
        r = cov / (std_x * std_y) if std_x > 0 and std_y > 0 else 0.0
        results[name] = {
            "pearson_r": float(r),
            "mean": float(mean_x),
            "std": float(std_x),
        }

    return results


def compute_calibration_curves(signals: list[dict], n_bins: int = 10) -> dict:
    """Bin each signal and compute mean nDCG per bin."""
    signal_names = [
        "gate_signal", "gate_cosine", "gate_bm25_norm",
        "local_sim", "local_dist",
    ]

    curves = {}
    for name in signal_names:
        vals = [s[name] for s in signals]
        if not vals or max(vals) == min(vals):
            continue

        bins = np.linspace(min(vals), max(vals), n_bins + 1)
        binned = defaultdict(list)
        for s in signals:
            v = s[name]
            # Find bin
            for i in range(len(bins) - 1):
                if bins[i] <= v < bins[i + 1] or (i == len(bins) - 2 and v == bins[i + 1]):
                    binned[i].append(s["ndcg"])
                    break

        curve = []
        for i in range(n_bins):
            if binned[i]:
                curve.append({
                    "bin_low": float(bins[i]),
                    "bin_high": float(bins[i + 1]),
                    "bin_center": float((bins[i] + bins[i + 1]) / 2),
                    "count": len(binned[i]),
                    "mean_ndcg": float(np.mean(binned[i])),
                    "std_ndcg": float(np.std(binned[i])),
                })
        curves[name] = curve

    return curves


def compute_disagreement_analysis(signals: list[dict]) -> dict:
    """When gate says 'local' but nDCG = 0 → disagreement."""
    total = len(signals)
    served_local = [s for s in signals if s["served_locally"]]
    served_cloud = [s for s in signals if not s["served_locally"]]

    local_bad = [s for s in served_local if s["ndcg"] == 0.0]
    local_good = [s for s in served_local if s["ndcg"] > 0.0]
    cloud_good = [s for s in served_cloud if s["ndcg"] > 0.0]
    cloud_bad = [s for s in served_cloud if s["ndcg"] == 0.0]

    def mean_signal(group, key):
        vals = [s[key] for s in group]
        return float(np.mean(vals)) if vals else 0.0

    return {
        "total_queries": total,
        "served_local": len(served_local),
        "served_cloud": len(served_cloud),
        "local_good_count": len(local_good),
        "local_bad_count": len(local_bad),
        "cloud_good_count": len(cloud_good),
        "cloud_bad_count": len(cloud_bad),
        "local_good_pct": len(local_good) / max(len(served_local), 1) * 100,
        "local_bad_pct": len(local_bad) / max(len(served_local), 1) * 100,
        "local_good_mean_gate_signal": mean_signal(local_good, "gate_signal"),
        "local_bad_mean_gate_signal": mean_signal(local_bad, "gate_signal"),
        "local_good_mean_cosine": mean_signal(local_good, "gate_cosine"),
        "local_bad_mean_cosine": mean_signal(local_bad, "gate_cosine"),
        "local_good_mean_bm25": mean_signal(local_good, "gate_bm25_norm"),
        "local_bad_mean_bm25": mean_signal(local_bad, "gate_bm25_norm"),
        "local_good_mean_ndcg": mean_signal(local_good, "ndcg"),
        "local_bad_mean_ndcg": mean_signal(local_bad, "ndcg"),
        "cloud_good_mean_ndcg": mean_signal(cloud_good, "ndcg"),
        "cloud_bad_mean_ndcg": mean_signal(cloud_bad, "ndcg"),
        # Can we distinguish local_bad from local_good using signals?
        "signal_separability": {
            "gate_signal_gap": abs(
                mean_signal(local_good, "gate_signal") - mean_signal(local_bad, "gate_signal")
            ),
            "cosine_gap": abs(
                mean_signal(local_good, "gate_cosine") - mean_signal(local_bad, "gate_cosine")
            ),
            "bm25_gap": abs(
                mean_signal(local_good, "gate_bm25_norm") - mean_signal(local_bad, "gate_bm25_norm")
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Calibration analysis")
    parser.add_argument("--csv", nargs="+", help="Path(s) to results CSV(s)")
    parser.add_argument("--output", default="benchmark/results/calibration", help="Output dir")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Find CSVs automatically if not specified
    csvs = list(args.csv) if args.csv else []
    if not csvs:
        results_dir = Path("benchmark/results")
        # BEIR datasets with per-query data
        for dataset in ["nfcorpus", "scifact", "trec-covid"]:
            for variant in ["parallel_hybrid", "reactive_cache", "full_hybrid"]:
                for gate_dir in sorted(results_dir.glob(f"{dataset}*gate*")):
                    csv_path = gate_dir / "results.csv"
                    if csv_path.exists():
                        csvs.append(str(csv_path))
            # Also non-gate sweep dirs
            for subdir in [dataset, f"{dataset}/full"]:
                base = results_dir / subdir
                if base.exists():
                    for variant_dir in base.iterdir():
                        csv_path = variant_dir / "results.csv"
                        if csv_path.exists() and "gate" not in variant_dir.name:
                            csvs.append(str(csv_path))
        # QReCC
        for subdir in results_dir.glob("qrecc*/full/*"):
            csv_path = subdir / "results.csv"
            if csv_path.exists():
                csvs.append(str(csv_path))
        for subdir in results_dir.glob("qrecc*_*_final"):
            csv_path = subdir / "results.csv"
            if csv_path.exists():
                csvs.append(str(csv_path))

    if not csvs:
        print("No CSV files found. Specify --csv manually.")
        sys.exit(1)

    print(f"Found {len(csvs)} CSV files")

    # Process each CSV
    all_results = {}
    for csv_path in csvs:
        name = Path(csv_path).parent.name
        parent = Path(csv_path).parent.parent.name
        label = f"{parent}/{name}"

        print(f"\n{'='*60}")
        print(f"Processing: {label}")
        print(f"{'='*60}")

        headers, rows = load_csv(csv_path)
        signals = [s for s in (extract_signals(r) for r in rows) if s is not None]

        if not signals:
            print(f"  No valid signals extracted from {len(rows)} rows")
            continue

        print(f"  Extracted {len(signals)} queries with valid signals")

        # Compute everything
        correlations = compute_correlations(signals)
        curves = compute_calibration_curves(signals)
        disagreement = compute_disagreement_analysis(signals)

        # Print summary
        print(f"\n  Correlations with nDCG:")
        for sig, stats in sorted(correlations.items(), key=lambda x: abs(x[1]["pearson_r"]), reverse=True):
            r = stats["pearson_r"]
            direction = "+" if r > 0 else "-"
            print(f"    {sig:25s}  r={r:+.4f} {direction}  mean={stats['mean']:.4f}")

        print(f"\n  Disagreement Analysis:")
        print(f"    Total queries:     {disagreement['total_queries']}")
        print(f"    Served locally:    {disagreement['served_local']} ({disagreement['served_local']/disagreement['total_queries']*100:.1f}%)")
        print(f"    Local GOOD:        {disagreement['local_good_count']} ({disagreement['local_good_pct']:.1f}% of local)")
        print(f"    Local BAD (ndcg=0): {disagreement['local_bad_count']} ({disagreement['local_bad_pct']:.1f}% of local)")
        print(f"    Cloud GOOD:        {disagreement['cloud_good_count']}")
        print(f"    Cloud BAD:         {disagreement['cloud_bad_count']}")

        print(f"\n  Signal Separability (good vs bad local):")
        sep = disagreement["signal_separability"]
        print(f"    gate_signal gap: {sep['gate_signal_gap']:.4f}")
        print(f"    cosine gap:      {sep['cosine_gap']:.4f}")
        print(f"    bm25 gap:        {sep['bm25_gap']:.4f}")

        print(f"\n  Mean signals for GOOD local serves:")
        print(f"    gate_signal={disagreement['local_good_mean_gate_signal']:.4f}  cosine={disagreement['local_good_mean_cosine']:.4f}  bm25={disagreement['local_good_mean_bm25']:.4f}")
        print(f"  Mean signals for BAD local serves:")
        print(f"    gate_signal={disagreement['local_bad_mean_gate_signal']:.4f}  cosine={disagreement['local_bad_mean_cosine']:.4f}  bm25={disagreement['local_bad_mean_bm25']:.4f}")

        all_results[label] = {
            "csv_path": csv_path,
            "n_queries": len(signals),
            "correlations": correlations,
            "calibration_curves": curves,
            "disagreement": disagreement,
        }

    # Save full results
    out_path = os.path.join(args.output, "calibration_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n\nFull results saved to: {out_path}")

    # Cross-dataset summary
    print(f"\n{'='*60}")
    print("CROSS-DATASET SUMMARY")
    print(f"{'='*60}")
    print(f"{'Dataset/Variant':<45s} {'Queries':>8s} {'Local%':>7s} {'Bad%':>6s} {'Best r':>8s} {'Sep':>7s}")
    print("-" * 85)
    for label, data in sorted(all_results.items()):
        d = data["disagreement"]
        # Best correlation
        best_r = max(abs(c["pearson_r"]) for c in data["correlations"].values())
        best_name = max(data["correlations"].items(), key=lambda x: abs(x[1]["pearson_r"]))[0]
        sep = d["signal_separability"]["gate_signal_gap"]
        local_pct = d["served_local"] / max(d["total_queries"], 1) * 100
        bad_pct = d["local_bad_pct"]
        print(f"{label:<45s} {data['n_queries']:>8d} {local_pct:>6.1f}% {bad_pct:>5.1f}% {best_r:>+7.4f} {sep:>7.4f}  (best: {best_name})")


if __name__ == "__main__":
    main()
