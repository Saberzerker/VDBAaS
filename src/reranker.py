# src/reranker.py
"""
Cross-Encoder Re-Ranker — self-calibrating precision layer.

Sits between VDB retrieval (recall) and routing confidence (precision).
The bi-encoder (E5) finds nearest vectors fast; the cross-encoder scores
actual query-document relevance by jointly encoding both texts.

Self-Calibration Architecture (Online Platt Scaling):
  - Starts with conservative sigmoid prior: (a=0.5, b=-3.0)
  - Identity pass-through for first 20 label updates (cold start)
  - After cold start: sigmoid(a * raw_score + b) converts to P(relevant)
  - Labels generated from routing outcomes (cloud fallback = implicit ground truth)
  - Online SGD updates (a, b) every query
  - Score gap heuristic as domain-agnostic safety net from query 0

Why not pre-fit on specific dataset:
  Pre-fitting on TREC-COVID couples the system to one domain forever.
  The online approach asks: "how does MiniLM behave on THIS deployment's data,
  with THIS embedding model, on THIS hardware?" Only that question matters.

  Per Platt scaling: Platt, J. (1999). "Probabilistic Outputs for Support
  Vector Machines." Extended to online SGD for streaming calibration.

Model: cross-encoder/ms-marco-MiniLM-L6-v2 (80M params, ~5ms for 10 docs on GPU)
Based on: MS MARCO passage ranking [Nogueira et al., 2019]

Author: Saberzerker
Date: 2026-04-19
"""

import math
import logging
import os
import threading
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

_CROSS_ENCODER = None
_RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")
_cross_encoder_lock = threading.Lock()


class OnlinePlattCalibrator:
    """Self-calibrating sigmoid that maps raw cross-encoder logits to P(relevant).

    Per Bug #1 fix: sliding window of 50 observations, batch logistic regression
    refit every 5 queries. Init always (a=0.5, b=-3.0). No offline loading.

    Labels from routing outcomes: cloud fallback = implicit ground truth.
    local doc in cloud top-k → label=1, else label=0.

    Based on: Platt (1999). "Probabilistic Outputs for SVMs."
    Extended: sliding window + batch refit for online deployment.
    """

    def __init__(
        self,
        a: float = 0.5,
        b: float = -3.0,
        window_size: int = 50,
        refit_every: int = 5,
        min_updates_before_active: int = 20,
    ):
        self.a = a
        self.b = b
        self.window_size = window_size
        self.refit_every = refit_every
        self.min_updates_before_active = min_updates_before_active
        self.n_updates = 0
        self._query_count = 0  # Per Bug #1: counts queries, not individual labels
        # Sliding window: (raw_score, label) pairs
        self._window: deque = deque(maxlen=window_size)

    def calibrate(self, raw_score: float) -> float:
        """Convert raw cross-encoder logit to P(relevant).

        During cold start (< min_updates): identity pass-through.
        After cold start: sigmoid(a * score + b) maps to [0, 1].
        """
        if self.n_updates < self.min_updates_before_active:
            return raw_score  # Per cold start: trust raw scores, rely on gap heuristic
        return 1.0 / (1.0 + math.exp(-(self.a * raw_score + self.b)))

    def update(self, raw_score: float, label: float) -> None:
        """Append observation to sliding window. Refit handled by end_query()."""
        self._window.append((float(raw_score), float(label)))
        self.n_updates += 1

    def end_query(self) -> None:
        """Called once per query after all labels for that query are fed.

        Per Bug #1 spec: refit every 5 queries via logistic regression
        on sliding window of 50 observations.
        """
        self._query_count += 1
        if (self._query_count % self.refit_every == 0
                and len(self._window) >= 10):
            self._batch_refit()

    def _batch_refit(self) -> None:
        """Refit (a, b) via logistic regression on sliding window.

        Per Bug #1: sklearn LogisticRegression on X=[[raw_score]], y=[label].
        Maps to Platt scaling: P(y=1|s) = sigmoid(a*s + b) where a=coef, b=intercept.
        """
        try:
            from sklearn.linear_model import LogisticRegression

            scores = np.array([s for s, _ in self._window]).reshape(-1, 1)
            labels = np.array([l for _, l in self._window])

            # Need at least 2 classes for logistic regression
            unique_labels = set(labels)
            if len(unique_labels) < 2:
                return

            clf = LogisticRegression(
                solver='lbfgs', max_iter=200, penalty=None, warm_start=False
            )
            clf.fit(scores, labels)

            new_a = float(clf.coef_[0][0])
            new_b = float(clf.intercept_[0])

            # Sanity check: reject pathological fits
            if abs(new_a) > 50 or abs(new_b) > 100:
                logger.warning(
                    f"[CALIBRATOR] Rejected pathological fit: a={new_a:.2f}, b={new_b:.2f}"
                )
                return

            self.a = new_a
            self.b = new_b
            logger.info(
                f"[CALIBRATOR] Batch refit: a={self.a:.4f}, b={self.b:.4f}, "
                f"window={len(self._window)}, queries={self._query_count}"
            )
        except Exception as e:
            logger.warning(f"[CALIBRATOR] Batch refit failed: {e}")

    def is_calibrated(self) -> bool:
        return self.n_updates >= self.min_updates_before_active

    def status(self) -> Dict:
        return {
            "a": self.a,
            "b": self.b,
            "n_updates": self.n_updates,
            "query_count": self._query_count,
            "window_size": len(self._window),
            "calibrated": self.is_calibrated(),
        }


# Global calibrator instance — one per deployment, learns continuously
_calibrator = OnlinePlattCalibrator()


def get_calibrator() -> OnlinePlattCalibrator:
    """Access the global calibrator for routing feedback updates."""
    return _calibrator


def _get_cross_encoder():
    global _CROSS_ENCODER
    if _CROSS_ENCODER is None:
        with _cross_encoder_lock:
            if _CROSS_ENCODER is None:
                from sentence_transformers import CrossEncoder

                logger.info(f"[RERANKER] Loading cross-encoder: {_RERANKER_MODEL}")
                _CROSS_ENCODER = CrossEncoder(_RERANKER_MODEL, max_length=512)
                logger.info("[RERANKER] Cross-encoder loaded")
    return _CROSS_ENCODER


def rerank(
    query_text: str,
    doc_texts: List[str],
    doc_ids: List[str],
    top_k: int = 10,
) -> List[Dict]:
    """
    Re-rank documents by actual query-document relevance.

    Returns list of dicts sorted by reranker score (descending):
      [{"id": ..., "score": ..., "raw_score": ..., "text": ...}, ...]

    score: calibrated P(relevant) after Platt scaling (or raw during cold start)
    raw_score: original cross-encoder logit (kept for calibration updates)
    """
    if not doc_texts:
        return []

    model = _get_cross_encoder()

    pairs = [(query_text, doc_text) for doc_text in doc_texts]
    raw_scores = model.predict(pairs, show_progress_bar=False)

    ranked = []
    for i, raw_score in enumerate(raw_scores):
        calibrated = _calibrator.calibrate(float(raw_score))
        ranked.append(
            {
                "id": doc_ids[i],
                "score": calibrated,
                "raw_score": float(raw_score),
                "text": doc_texts[i],
            }
        )

    ranked.sort(key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]


def rerank_with_threshold(
    query_text: str,
    doc_texts: List[str],
    doc_ids: str,
    relevance_threshold: float = 0.5,
    top_k: int = 10,
) -> Tuple[List[Dict], float, List[Dict]]:
    """
    Re-rank, calibrate, and apply score gap heuristic.

    Returns (relevant_docs, best_calibrated_score, all_reranked_with_raw).
    all_reranked_with_raw contains ALL reranked results with raw_score for
    calibration feedback — even when gap heuristic forces cloud.

    Threshold applied to RAW scores (logit space) which is stable across
    calibration regimes. During cold start, calibrated == raw. After
    calibration, raw logit > 0 ≈ P(relevant) > 0.5. The threshold
    relevance_threshold is interpreted in raw logit space: default 0.5
    means cross-encoder must be at least mildly positive.

    Adaptive gap heuristic (THEORY.md §19.2):
    Gap check only fires when best raw score is below confidence floor.
    High raw score + small gap = correct homogeneity (TREC-COVID).
    Low raw score + small gap = genuine uncertainty → force cloud.
    Based on: The Reranking Tax [arXiv 2026].
    """
    ranked = rerank(query_text, doc_texts, doc_ids, top_k=top_k)

    if not ranked:
        return [], -10.0, []

    best_raw = ranked[0]["raw_score"]
    best_calibrated = ranked[0]["score"]

    # Per adaptive gap heuristic (THEORY.md §19.2):
    # Use raw scores (regime-stable across calibration cold-start/active).
    # Gap check fires when best_raw is in ambiguous range [< 3.0].
    # Above 3.0 the cross-encoder is confident even with small gap
    # (e.g., TREC-COVID homogeneous results — all genuinely relevant).
    # Based on: The Reranking Tax [arXiv 2026] — gap heuristic effective
    # only when absolute score indicates genuine uncertainty.
    GAP_THRESHOLD = 0.15
    RAW_CONFIDENCE_FLOOR = 3.0  # raw logit > 3.0 = confident, skip gap

    if len(ranked) >= 2 and best_raw < RAW_CONFIDENCE_FLOOR:
        gap = ranked[0]["raw_score"] - ranked[1]["raw_score"]
        if gap < GAP_THRESHOLD:
            logger.info(
                f"[RERANKER] Score gap too small ({gap:.4f}) at low confidence "
                f"(raw={best_raw:.4f} < {RAW_CONFIDENCE_FLOOR}), "
                f"forcing cloud"
            )
            return [], best_raw, ranked

    # Threshold in raw logit space — stable across calibration regimes.
    # raw > relevance_threshold means cross-encoder confidently positive.
    relevant = [r for r in ranked if r["raw_score"] >= relevance_threshold]

    return relevant, best_calibrated, ranked


def feed_calibration_signal(
    local_raw_scores: List[float],
    local_ids: List[str],
    cloud_ids: Optional[List[str]] = None,
    is_reformulation: bool = False,
) -> None:
    """Feed implicit calibration signals from routing outcomes.

    Per Bug #1 fix: labels from cloud overlap (cloud_top_k = ground truth).
    Sliding window of 50, batch logistic regression refit every 5 queries.

    Signal 1 (cloud comparison): local doc in cloud top-k → label=1, else 0.
    Signal 2 (reformulation): previous local result was wrong → label=0.

    Per Jansen et al. (2009): reformulation implies dissatisfaction.
    """
    cal = _calibrator

    if cloud_ids is not None:
        # Signal 1: Cloud fallback as ground truth comparison
        # Per Bug #1 spec: label=1 if local_candidate.id in cloud_top_5_ids
        cloud_set = set(str(cid) for cid in cloud_ids[:5])
        for raw_score, lid in zip(local_raw_scores, local_ids):
            label = 1.0 if str(lid) in cloud_set else 0.0
            cal.update(raw_score, label)

    elif is_reformulation and local_raw_scores:
        # Signal 2: Reformulation as dissatisfaction proxy
        for raw_score in local_raw_scores[:3]:
            cal.update(raw_score, label=0.0)

    # Per Bug #1: batch refit at query boundary
    cal.end_query()

    if cal.n_updates % 5 == 0 and cal.n_updates > 0:
        logger.info(
            f"[CALIBRATOR] Updates={cal.n_updates}, "
            f"a={cal.a:.4f}, b={cal.b:.4f}, "
            f"active={cal.is_calibrated()}"
        )
