"""Experiment utilities: reproducibility, config loading and aggregation."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Seed every RNG used by the project."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_determinism(benchmark: bool = False) -> None:
    """Trade a little speed for deterministic cuDNN kernels."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = benchmark


def load_config(path: str) -> Dict[str, Any]:
    """Load a JSON experiment configuration."""
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def kfold_indices(
    num_samples: int,
    n_splits: int = 5,
    seed: int = 42,
) -> List[np.ndarray]:
    """Shuffled k-fold indices over the normal training set.

    Each returned array is one held-out fold. The memory bank for that fold is
    built from the complement, which measures sensitivity to the normal subset.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    indices = np.arange(num_samples)
    np.random.RandomState(seed).shuffle(indices)
    return [fold.astype(np.int64) for fold in np.array_split(indices, n_splits)]


def summarize(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """Mean, standard deviation and range of a metric across folds/categories."""
    clean = np.asarray(
        [v for v in values if v is not None and np.isfinite(v)],
        dtype=np.float64,
    )
    if clean.size == 0:
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    std = float(clean.std(ddof=1)) if clean.size > 1 else 0.0
    return {
        "mean": float(clean.mean()),
        "std": std,
        "min": float(clean.min()),
        "max": float(clean.max()),
        "n": int(clean.size),
    }


def paired_wilcoxon(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> Dict[str, float]:
    """Two-sided Wilcoxon signed-rank test over paired per-category scores."""
    from scipy.stats import wilcoxon

    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return {"statistic": float("nan"), "p_value": float("nan")}
    statistic, p_value = wilcoxon(a[mask], b[mask])
    return {"statistic": float(statistic), "p_value": float(p_value)}


def save_json(data: Any, path: str) -> None:
    """Persist JSON with NaN/Inf converted to null."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(to_serializable(data), handle, indent=2)


def to_serializable(value: Any) -> Any:
    """Recursively convert NumPy types and non-finite floats for JSON output."""
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_serializable(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value
