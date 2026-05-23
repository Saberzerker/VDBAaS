"""Per-turn quality analysis for QReCC results.

Validates Claim 2: anchor-driven retrieval improves quality over session turns.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def analyze_per_turn(results_path: str):
    data = json.loads(Path(results_path).read_text())
    queries = data["queries"]

    # Group by turn number
    turn_stats = defaultdict(lambda: {
        "ndcg": [], "mrr": [], "recall": [], "success": [], "local_hit": []
    })

    for q in queries:
        # Extract turn number from query_id (QReCC format: conversation_turn)
        qid = q.get("query_id", "")
        parts = qid.rsplit("_", 1)
        try:
            turn = int(parts[1]) if len(parts) == 2 else 0
        except (ValueError, IndexError):
            turn = 0

        metrics = q.get("metrics", {})
        turn_stats[turn]["ndcg"].append(metrics.get("ndcg_at_k", 0))
        turn_stats[turn]["mrr"].append(metrics.get("mrr_at_k", 0))
        turn_stats[turn]["recall"].append(metrics.get("recall_at_k", 0))
        turn_stats[turn]["success"].append(metrics.get("success_at_1", 0))
        src = q.get("source", "")
        turn_stats[turn]["local_hit"].append(
            1 if src in ("t1", "t2", "local", "tier1", "tier2") else 0
        )

    print("Turn | Count | nDCG@5 | MRR@5 | Recall@5 | Succ@1 | Local%")
    print("-" * 70)

    for turn in sorted(turn_stats.keys()):
        s = turn_stats[turn]
        n = len(s["ndcg"])
        if n < 5:
            continue
        ndcg = sum(s["ndcg"]) / n
        mrr = sum(s["mrr"]) / n
        recall = sum(s["recall"]) / n
        success = sum(s["success"]) / n
        local = sum(s["local_hit"]) / n * 100
        print(f"{turn:4d} | {n:5d} | {ndcg:.4f} | {mrr:.4f} | {recall:.4f} | {success:.4f} | {local:.1f}%")

    # Aggregate: turn 1 vs later turns
    t1 = turn_stats.get(1, turn_stats.get(0, None))
    later_ndcg = []
    later_mrr = []
    later_local = []
    for turn in sorted(turn_stats.keys()):
        if turn > 1:
            later_ndcg.extend(turn_stats[turn]["ndcg"])
            later_mrr.extend(turn_stats[turn]["mrr"])
            later_local.extend(turn_stats[turn]["local_hit"])

    if t1:
        n1 = len(t1["ndcg"])
        print(f"\nTurn 1: nDCG={sum(t1['ndcg'])/n1:.4f}, MRR={sum(t1['mrr'])/n1:.4f}, Local={sum(t1['local_hit'])/n1*100:.1f}%")
    if later_ndcg:
        nl = len(later_ndcg)
        print(f"Turn 2+: nDCG={sum(later_ndcg)/nl:.4f}, MRR={sum(later_mrr)/nl:.4f}, Local={sum(later_local)/nl*100:.1f}%")

    # Cloud comparison
    cloud_path = Path(results_path).parent.parent / "cloud_only" / "results.json"
    if cloud_path.exists():
        cloud_data = json.loads(cloud_path.read_text())
        cloud_queries = cloud_data["queries"]
        cloud_turn_stats = defaultdict(lambda: {"ndcg": [], "mrr": []})
        for q in cloud_queries:
            qid = q.get("query_id", "")
            parts = qid.rsplit("_", 1)
            try:
                turn = int(parts[1]) if len(parts) == 2 else 0
            except (ValueError, IndexError):
                turn = 0
            metrics = q.get("metrics", {})
            cloud_turn_stats[turn]["ndcg"].append(metrics.get("ndcg_at_k", 0))
            cloud_turn_stats[turn]["mrr"].append(metrics.get("mrr_at_k", 0))

        print("\n--- Cloud-only per-turn ---")
        print("Turn | Count | nDCG@5 | MRR@5")
        print("-" * 45)
        for turn in sorted(cloud_turn_stats.keys()):
            s = cloud_turn_stats[turn]
            n = len(s["ndcg"])
            if n < 5:
                continue
            ndcg = sum(s["ndcg"]) / n
            mrr = sum(s["mrr"]) / n
            print(f"{turn:4d} | {n:5d} | {ndcg:.4f} | {mrr:.4f}")

        # Delta: hybrid vs cloud per turn
        print("\n--- Delta (hybrid - cloud) per turn ---")
        print("Turn | nDCG delta | MRR delta")
        print("-" * 40)
        for turn in sorted(set(turn_stats.keys()) & set(cloud_turn_stats.keys())):
            s_h = turn_stats[turn]
            s_c = cloud_turn_stats[turn]
            n_h = len(s_h["ndcg"])
            n_c = len(s_c["ndcg"])
            if n_h < 5 or n_c < 5:
                continue
            d_ndcg = sum(s_h["ndcg"]) / n_h - sum(s_c["ndcg"]) / n_c
            d_mrr = sum(s_h["mrr"]) / n_h - sum(s_c["mrr"]) / n_c
            print(f"{turn:4d} | {d_ndcg:+.4f}   | {d_mrr:+.4f}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\makar\new_vdb_testing\benchmark\results\qrecc\full\parallel_hybrid\results.json"
    analyze_per_turn(path)