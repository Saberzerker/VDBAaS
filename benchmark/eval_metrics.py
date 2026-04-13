"""Small ranking-metric helpers for labeled benchmark runs."""

from __future__ import annotations

import math
from typing import Any, Iterable


def compute_ranking_metrics(
    returned_ids: Iterable[str],
    expected_ids: Iterable[str],
    *,
    k: int,
) -> dict[str, float] | None:
    """Compute retrieval metrics for one labeled query."""
    returned = [str(item_id) for item_id in returned_ids][:k]
    expected = [str(item_id) for item_id in expected_ids]
    if not expected:
        return None

    expected_set = set(expected)
    hits = [item_id in expected_set for item_id in returned]
    hit_count = sum(hits)

    recall = hit_count / len(expected_set)
    precision = hit_count / max(len(returned), 1)
    success_at_1 = 1.0 if returned and returned[0] in expected_set else 0.0

    reciprocal_rank = 0.0
    for rank, item_id in enumerate(returned, start=1):
        if item_id in expected_set:
            reciprocal_rank = 1.0 / rank
            break

    dcg = 0.0
    for rank, is_relevant in enumerate(hits, start=1):
        if is_relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    ndcg = dcg / idcg if idcg else 0.0

    return {
        'recall_at_k': recall,
        'precision_at_k': precision,
        'mrr_at_k': reciprocal_rank,
        'ndcg_at_k': ndcg,
        'success_at_1': success_at_1,
    }


def summarize_query_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Average retrieval metrics over labeled rows."""
    labeled_rows = [row for row in rows if row.get('recall_at_k') is not None]
    summary: dict[str, float] = {
        'labeled_queries': float(len(labeled_rows)),
        'unlabeled_queries': float(max(len(rows) - len(labeled_rows), 0)),
        'labeled_query_fraction': (len(labeled_rows) / len(rows)) if rows else 0.0,
    }
    metric_names = [
        'recall_at_k',
        'precision_at_k',
        'mrr_at_k',
        'ndcg_at_k',
        'success_at_1',
    ]
    for metric_name in metric_names:
        values = [
            float(row[metric_name])
            for row in labeled_rows
            if row.get(metric_name) is not None
        ]
        if values:
            summary[f'mean_{metric_name}'] = sum(values) / len(values)
    return summary
