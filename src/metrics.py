"""Evaluation metrics for one-class anomaly detection on MVTec AD.

All functions operate on NumPy arrays. Image-level metrics consume 1-D label
and score vectors; pixel-level metrics consume aligned lists of 2-D score maps
and binary ground-truth masks.

References:
    Bergmann et al., "The MVTec Anomaly Detection Dataset: A Comprehensive
    Real-World Dataset for Unsupervised Anomaly Detection", IJCV 2021.
    Bergmann et al., "Uninformed Students: Student-Teacher Anomaly Detection
    with Discriminative Latent Embeddings", CVPR 2020 (PRO metric).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Image-level metrics
# ---------------------------------------------------------------------------
def image_auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the ROC curve for image-level anomaly scores."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def image_average_precision(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the precision-recall curve for image-level anomaly scores."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, s))


def f1_at_best_threshold(y_true: Sequence[int], scores: Sequence[float]) -> Dict[str, float]:
    """Return the maximum F1 score and the threshold that achieves it."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return {
            "f1": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "threshold": float("nan"),
        }

    precision, recall, thresholds = precision_recall_curve(y, s)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    best = int(np.nanargmax(f1))
    # precision_recall_curve returns len(thresholds) + 1 points; the last
    # point (precision=1, recall=0) has no associated threshold.
    threshold = float(thresholds[best]) if best < len(thresholds) else float(thresholds[-1])
    return {
        "f1": float(f1[best]),
        "precision": float(precision[best]),
        "recall": float(recall[best]),
        "threshold": threshold,
    }


def per_defect_type_auroc(
    y_true: Sequence[int],
    scores: Sequence[float],
    defect_types: Sequence[str],
) -> Dict[str, float]:
    """AUROC per anomaly type, comparing that defect type against all normal images."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    d = np.asarray(defect_types)

    good = y == 0
    result: Dict[str, float] = {}
    for name in sorted(set(d[y == 1])):
        positive = d == name
        if positive.sum() == 0 or good.sum() == 0:
            continue
        mask = good | positive
        if y[mask].min() == y[mask].max():
            continue
        result[str(name)] = float(roc_auc_score(y[mask], s[mask]))
    return result


# ---------------------------------------------------------------------------
# Pixel-level metrics
# ---------------------------------------------------------------------------
def upsample_score_map(
    patch_scores: Sequence[float],
    grid_hw: Tuple[int, int],
    out_hw: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Reshape a flat patch-score vector and upsample it to the image grid."""
    tensor = torch.as_tensor(np.asarray(patch_scores, dtype=np.float32))
    tensor = tensor.reshape(1, 1, grid_hw[0], grid_hw[1])
    tensor = F.interpolate(
        tensor,
        size=(out_hw[0], out_hw[1]),
        mode="bilinear",
        align_corners=False,
    )
    return tensor.squeeze(0).squeeze(0).cpu().numpy()


def pixel_auroc(
    score_maps: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
) -> float:
    """Pixel-level AUROC over all images pooled together."""
    y = np.concatenate([np.asarray(m, dtype=np.float64).ravel() > 0.5 for m in masks])
    s = np.concatenate([np.asarray(sm, dtype=np.float64).ravel() for sm in score_maps])
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y.astype(np.int8), s))


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """NumPy 2.x renamed ``trapz`` to ``trapezoid``; support both."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(y, x))
    return float(np.trapz(y, x))


def aupro(
    score_maps: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    fpr_limit: float = 0.3,
    n_thresholds: int = 50,
) -> float:
    """Area Under the Per-Region Overlap (AUPRO) curve.

    The PRO curve averages, for each threshold, the fraction of each connected
    ground-truth region that is covered by the prediction. It is integrated
    over FPR in [0, fpr_limit], which focuses the metric on the low-false-
    positive regime relevant to industrial inspection.
    """
    from scipy import ndimage

    score_maps = [np.asarray(s, dtype=np.float64) for s in score_maps]
    masks = [np.asarray(m, dtype=np.float64) for m in masks]

    all_scores = np.concatenate([s.ravel() for s in score_maps])
    if all_scores.size == 0:
        return float("nan")

    # Descending thresholds so that FPR increases monotonically.
    thresholds = np.unique(
        np.quantile(all_scores, np.linspace(1.0, 0.0, num=n_thresholds))
    )[::-1]

    fpr_counts = np.zeros(len(thresholds), dtype=np.float64)
    normal_total = 0.0
    per_image_tpr: List[np.ndarray] = []

    for score_map, mask in zip(score_maps, masks):
        score_flat = score_map.ravel()
        mask_bool = mask.ravel() > 0.5

        above = score_flat[None, :] >= thresholds[:, None]  # (T, P)
        normal = ~mask_bool
        fpr_counts += (above & normal[None, :]).sum(axis=1)
        normal_total += float(normal.sum())

        if mask_bool.any():
            labels, num_regions = ndimage.label(
                mask_bool.reshape(mask.shape),
                structure=np.ones((3, 3), dtype=int),
            )
            label_flat = labels.ravel()
            region_fractions: List[np.ndarray] = []
            for region_id in range(1, num_regions + 1):
                region = label_flat == region_id
                size = int(region.sum())
                if size == 0:
                    continue
                hits = above[:, region].sum(axis=1)
                region_fractions.append(hits / size)
            if region_fractions:
                per_image_tpr.append(np.mean(region_fractions, axis=0))

    if not per_image_tpr or normal_total == 0:
        return float("nan")

    tpr = np.mean(per_image_tpr, axis=0)
    fpr = fpr_counts / normal_total

    order = np.argsort(fpr)
    fpr = np.clip(fpr[order], 0.0, 1.0)
    tpr = tpr[order]

    if fpr[0] > 0.0:
        fpr = np.concatenate([[0.0], fpr])
        tpr = np.concatenate([[0.0], tpr])

    if fpr[-1] < fpr_limit:
        area = _trapezoid(tpr, fpr)
    else:
        tpr_at_limit = np.interp(fpr_limit, fpr, tpr)
        keep = fpr < fpr_limit
        fpr_clipped = np.concatenate([fpr[keep], [fpr_limit]])
        tpr_clipped = np.concatenate([tpr[keep], [tpr_at_limit]])
        area = _trapezoid(tpr_clipped, fpr_clipped)

    return float(area / fpr_limit)


def pixel_metrics(
    score_maps: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    fpr_limit: float = 0.3,
    n_thresholds: int = 50,
) -> Dict[str, float]:
    """Convenience wrapper returning pixel AUROC and AUPRO."""
    return {
        "pixel_auroc": pixel_auroc(score_maps, masks),
        "aupro": aupro(score_maps, masks, fpr_limit=fpr_limit, n_thresholds=n_thresholds),
    }
