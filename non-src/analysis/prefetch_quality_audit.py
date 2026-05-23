"""
Prefetch Quality Audit: Compute 5-turn reuse rates per anchor.

Post-hoc analysis that joins admission logs and reuse logs to answer:
  - Of vectors admitted by each anchor, what fraction appear in future top-k results?
  - Do strong anchors have higher reuse rates than weak anchors?
  - Is the 0.08 nDCG gap due to admission quality or capacity?

Usage:
    python scripts/prefetch_quality_audit.py \
        --admission-dir benchmark/results/smoke_mp/decay_on \
        --passes 3

Based on: revised metric B from prefetch quality discussion.
  "Did prefetched vectors from turn N help turns N+1 through N+5?"
  This is the correct metric — not cloud top-k overlap, which measures
  immediate relevance, not session-level reuse.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_logs(audit_dir: Path, pass_num: int):
    """Load admission and reuse logs for a given pass."""
    admission_path = audit_dir / f"pass{pass_num}_admission_log.json"
    reuse_path = audit_dir / f"pass{pass_num}_reuse_log.json"

    admission_log = []
    reuse_log = []

    if admission_path.exists():
        with open(admission_path) as f:
            admission_log = json.load(f)

    if reuse_path.exists():
        with open(reuse_path) as f:
            reuse_log = json.load(f)

    return admission_log, reuse_log


def compute_reuse_rates(admission_log, reuse_log, window=5):
    """
    Compute 5-turn reuse rate per anchor.

    For each admission event at turn T:
      admitted_ids = set of doc_ids admitted by anchor A at turn T
      reuse_count = number of turns in [T+1, T+window] where ANY admitted_id
                    appears in that turn's top-k results
      reuse_rate = reuse_count / window

    Also compute per-anchor aggregate: across all admissions by anchor A,
    what fraction of admitted vectors appear in future top-k results?
    """
    # Build turn -> top-k mapping from reuse log
    turn_topk = {}
    for entry in reuse_log:
        turn = entry["turn"]
        topk_ids = set(entry.get("topk_ids", []))
        t2_ids = set(entry.get("t2_ids_in_topk", []))
        turn_topk[turn] = {
            "topk": topk_ids,
            "t2_in_topk": t2_ids,
            "source": entry.get("source", ""),
        }

    # Group admissions by anchor
    anchor_admissions = defaultdict(list)
    for entry in admission_log:
        anchor_id = entry.get("anchor_id")
        anchor_admissions[anchor_id].append(entry)

    # Compute reuse rates
    results = []
    max_turn = max(turn_topk.keys()) if turn_topk else 0

    for anchor_id, admissions in anchor_admissions.items():
        total_admitted = 0
        total_reused = 0
        total_t2_reused = 0  # admitted vectors that appear in T2 portion of top-k
        per_admission = []

        for adm in admissions:
            turn = adm["turn"]
            doc_id = adm["doc_id"]
            adm_type = adm["admission_type"]

            total_admitted += 1

            # Check if this doc_id appears in any future turn's top-k within window
            reused = False
            t2_reused = False
            for future_turn in range(turn + 1, min(turn + window + 1, max_turn + 1)):
                if future_turn in turn_topk:
                    if doc_id in turn_topk[future_turn]["topk"]:
                        reused = True
                    if doc_id in turn_topk[future_turn]["t2_in_topk"]:
                        t2_reused = True

            if reused:
                total_reused += 1
            if t2_reused:
                total_t2_reused += 1

            per_admission.append({
                "turn": turn,
                "doc_id": doc_id,
                "admission_type": adm_type,
                "reused_in_window": reused,
                "t2_reused_in_window": t2_reused,
            })

        reuse_rate = total_reused / total_admitted if total_admitted > 0 else 0.0
        t2_reuse_rate = total_t2_reused / total_admitted if total_admitted > 0 else 0.0

        results.append({
            "anchor_id": anchor_id,
            "admission_type": admissions[0]["admission_type"] if admissions else "unknown",
            "total_admitted": total_admitted,
            "total_reused": total_reused,
            "total_t2_reused": total_t2_reused,
            "reuse_rate": round(reuse_rate, 4),
            "t2_reuse_rate": round(t2_reuse_rate, 4),
            "per_admission": per_admission,
        })

    return results


def compute_aggregate_stats(results):
    """Compute aggregate statistics across all anchors."""
    if not results:
        return {}

    total_admitted = sum(r["total_admitted"] for r in results)
    total_reused = sum(r["total_reused"] for r in results)
    total_t2_reused = sum(r["total_t2_reused"] for r in results)

    # Separate reactive vs predictive
    reactive = [r for r in results if r["admission_type"] == "reactive"]
    predictive = [r for r in results if r["admission_type"] == "predictive"]

    reactive_admitted = sum(r["total_admitted"] for r in reactive)
    reactive_reused = sum(r["total_reused"] for r in reactive)
    predictive_admitted = sum(r["total_admitted"] for r in predictive)
    predictive_reused = sum(r["total_reused"] for r in predictive)

    return {
        "total_admitted": total_admitted,
        "total_reused": total_reused,
        "overall_reuse_rate": round(total_reused / total_admitted, 4) if total_admitted > 0 else 0.0,
        "total_t2_reused": total_t2_reused,
        "overall_t2_reuse_rate": round(total_t2_reused / total_admitted, 4) if total_admitted > 0 else 0.0,
        "reactive_admitted": reactive_admitted,
        "reactive_reused": reactive_reused,
        "reactive_reuse_rate": round(reactive_reused / reactive_admitted, 4) if reactive_admitted > 0 else 0.0,
        "predictive_admitted": predictive_admitted,
        "predictive_reused": predictive_reused,
        "predictive_reuse_rate": round(predictive_reused / predictive_admitted, 4) if predictive_admitted > 0 else 0.0,
        "n_anchors": len(results),
        "per_anchor_reuse_rates": [r["reuse_rate"] for r in results],
        "mean_anchor_reuse_rate": round(float(np.mean([r["reuse_rate"] for r in results])), 4),
        "median_anchor_reuse_rate": round(float(np.median([r["reuse_rate"] for r in results])), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Prefetch quality audit: 5-turn reuse rates")
    parser.add_argument("--admission-dir", required=True, help="Directory with pass*_log.json files")
    parser.add_argument("--passes", type=int, default=3, help="Number of passes to analyze")
    parser.add_argument("--window", type=int, default=5, help="Turn window for reuse (default: 5)")
    parser.add_argument("--output", default=None, help="Output file (default: <admission-dir>/reuse_audit.json)")
    args = parser.parse_args()

    audit_dir = Path(args.admission_dir)

    all_pass_stats = []

    for pass_num in range(1, args.passes + 1):
        print(f"\n{'=' * 70}")
        print(f"PASS {pass_num} — PREFETCH QUALITY AUDIT")
        print(f"{'=' * 70}")

        admission_log, reuse_log = load_logs(audit_dir, pass_num)

        if not admission_log:
            print(f"  No admission log found for pass {pass_num}, skipping")
            continue

        if not reuse_log:
            print(f"  No reuse log found for pass {pass_num}, skipping")
            continue

        print(f"  Admission entries: {len(admission_log)}")
        print(f"  Reuse entries:     {len(reuse_log)}")

        results = compute_reuse_rates(admission_log, reuse_log, window=args.window)
        stats = compute_aggregate_stats(results)

        print("\n  AGGREGATE STATS:")
        print(f"    Total admitted:          {stats.get('total_admitted', 0)}")
        print(f"    Total reused (5-turn):   {stats.get('total_reused', 0)}")
        print(f"    Overall reuse rate:      {stats.get('overall_reuse_rate', 0):.4f}")
        print(f"    T2 reuse rate:           {stats.get('overall_t2_reuse_rate', 0):.4f}")
        print(f"    Reactive admitted:      {stats.get('reactive_admitted', 0)}")
        print(f"    Reactive reuse rate:     {stats.get('reactive_reuse_rate', 0):.4f}")
        print(f"    Predictive admitted:    {stats.get('predictive_admitted', 0)}")
        print(f"    Predictive reuse rate:  {stats.get('predictive_reuse_rate', 0):.4f}")
        print(f"    Anchors:                 {stats.get('n_anchors', 0)}")
        print(f"    Mean anchor reuse rate:  {stats.get('mean_anchor_reuse_rate', 0):.4f}")
        print(f"    Median anchor reuse rate:{stats.get('median_anchor_reuse_rate', 0):.4f}")

        # Per-anchor breakdown
        print("\n  PER-ANCHOR BREAKDOWN:")
        print(f"    {'Anchor':>8} {'Type':>12} {'Admitted':>9} {'Reused':>7} {'Rate':>6} {'T2Rate':>7}")
        print(f"    {'-'*8} {'-'*12} {'-'*9} {'-'*7} {'-'*6} {'-'*7}")
        for r in sorted(results, key=lambda x: x["reuse_rate"], reverse=True)[:20]:
            print(f"    {str(r['anchor_id']):>8} {r['admission_type']:>12} "
                  f"{r['total_admitted']:>9} {r['total_reused']:>7} "
                  f"{r['reuse_rate']:>6.4f} {r['t2_reuse_rate']:>7.4f}")

        all_pass_stats.append({
            "pass": pass_num,
            "aggregate": stats,
            "per_anchor": results,
        })

    # Save full results
    output_path = Path(args.output) if args.output else audit_dir / "reuse_audit.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove per_admission details for compact output
    compact_stats = []
    for ps in all_pass_stats:
        compact = {
            "pass": ps["pass"],
            "aggregate": ps["aggregate"],
            "per_anchor": [
                {k: v for k, v in r.items() if k != "per_admission"}
                for r in ps["per_anchor"]
            ],
        }
        compact_stats.append(compact)

    with open(output_path, "w") as f:
        json.dump(compact_stats, f, indent=2)

    print(f"\nAudit results saved to: {output_path}")

    # ---- Diagnosis ----
    if all_pass_stats:
        last_pass = all_pass_stats[-1]["aggregate"]
        reuse_rate = last_pass.get("overall_reuse_rate", 0)
        print(f"\n{'=' * 70}")
        print("DIAGNOSIS")
        print(f"{'=' * 70}")
        if reuse_rate >= 0.40:
            print("  Reuse rate >= 40%: Prefetch is working well.")
            print("  The 0.08 gap is likely capacity or T1 noise, not admission quality.")
            print("  Recommendation: Increase T2 size or reduce T1 noise.")
        elif reuse_rate >= 0.25:
            print("  Reuse rate 25-40%: Mixed quality. Some anchors predict well, others don't.")
            print("  Recommendation: Anchor-level quality filtering (admit only from strong anchors).")
        else:
            print("  Reuse rate < 25%: Most prefetched vectors are irrelevant.")
            print("  Recommendation: Admission gate is warranted, but gate on anchor quality,")
            print("  not query similarity (to avoid filtering future-relevant vectors).")


if __name__ == "__main__":
    main()