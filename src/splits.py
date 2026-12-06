"""Deterministic train/validation splitting for normal-only validation.

Used to select anomaly-score thresholds and preprocessing settings without ever
touching the test set (see ``docs/plans/PHASE_2_preprocessing_plan.md``).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def train_val_indices(
    n: int,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Split ``n`` indices into disjoint (train, val) index arrays.

    Deterministic for a given ``(n, val_ratio, seed)``. At least one sample is
    kept in each split.
    """
    if n < 2:
        raise ValueError(f"Need at least 2 samples to split, got {n}")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}")

    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    n_val = int(round(n * val_ratio))
    n_val = min(max(1, n_val), n - 1)

    val_idx = np.sort(perm[:n_val])
    train_idx = np.sort(perm[n_val:])
    return train_idx, val_idx
