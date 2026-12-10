"""Leakage-free threshold selection and thresholded metrics.

Thresholds are chosen on **normal-only validation** scores (a percentile of the
normal score distribution) and then applied unchanged to the test set. The
"oracle" F1 (best threshold on test) is kept available only to quantify how
optimistic a test-tuned F1 would be.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def percentile_threshold(normal_scores: Sequence[float], percentile: float = 99.0) -> float:
    """Threshold = percentile of normal validation scores."""
    arr = np.asarray(list(normal_scores), dtype=np.float64)
    if arr.size == 0:
        raise ValueError("normal_scores is empty")
    return float(np.percentile(arr, percentile))


def _predict(scores: Sequence[float], threshold: float) -> np.ndarray:
    return (np.asarray(list(scores), dtype=np.float64) >= float(threshold)).astype(int)


def f1_at_threshold(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> Dict[str, float]:
    """Precision/recall/F1 at a *fixed* threshold (no test threshold tuning)."""
    y = np.asarray(list(y_true), dtype=int)
    pred = _predict(scores, threshold)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "threshold": float(threshold),
    }


def balanced_accuracy_at_threshold(
    y_true: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> float:
    """Balanced accuracy = (TPR + TNR) / 2 at a fixed threshold."""
    y = np.asarray(list(y_true), dtype=int)
    pred = _predict(scores, threshold)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    return float((tpr + tnr) / 2.0)


def oracle_f1(y_true: Sequence[int], scores: Sequence[float]) -> Dict[str, float]:
    """Upper bound: F1 at the best threshold *on the given labels* (optimistic).

    Use only to quantify threshold optimism, never as a headline result.
    """
    y = np.asarray(list(y_true), dtype=int)
    arr = np.asarray(list(scores), dtype=np.float64)
    order = np.argsort(-arr)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    predicted_pos = np.arange(1, len(y_sorted) + 1)
    fp = predicted_pos - tp
    total_pos = int(y.sum())
    fn = total_pos - tp
    precision = np.divide(tp, predicted_pos, out=np.zeros_like(tp, dtype=float), where=predicted_pos > 0)
    recall = np.divide(tp, total_pos, out=np.zeros_like(tp, dtype=float), where=total_pos > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(precision, dtype=float), where=denom > 0)
    best = int(np.argmax(f1))
    threshold = float(arr[order][best])
    return {
        "f1": float(f1[best]),
        "precision": float(precision[best]),
        "recall": float(recall[best]),
        "threshold": threshold,
    }
