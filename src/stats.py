"""Paired statistics for comparing configurations across categories.

Used by ``scripts/analyze_preprocessing.py`` (and reusable for Phase 6). The unit
of analysis is the **category**: each configuration is summarised by its mean
over seeds per category, and two configurations are compared on the categories
they share (paired design). Implements what the Phase 2 plan pre-registered:
paired Wilcoxon signed-rank, Holm–Bonferroni correction, and a bootstrap 95% CI
of the mean difference over categories.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm–Bonferroni step-down adjusted p-values (NaNs are left as NaN)."""
    p = np.asarray(list(p_values), dtype=np.float64)
    adjusted = np.full_like(p, np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    m = valid.size
    if m == 0:
        return adjusted.tolist()
    order = valid[np.argsort(p[valid], kind="mergesort")]
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)  # enforce monotonicity
        adjusted[idx] = running
    return adjusted.tolist()


def bootstrap_ci_mean(
    values: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    """Percentile bootstrap CI of the mean (resampling the given units)."""
    x = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if x.size == 0:
        return {"low": float("nan"), "high": float("nan"), "n": 0}
    if x.size == 1:
        return {"low": float(x[0]), "high": float(x[0]), "n": 1}
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, x.size, size=(int(n_boot), x.size))
    means = x[idx].mean(axis=1)
    return {
        "low": float(np.percentile(means, 100 * alpha / 2)),
        "high": float(np.percentile(means, 100 * (1 - alpha / 2))),
        "n": int(x.size),
    }


def wilcoxon_p(differences: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value on paired differences.

    Returns 1.0 when every difference is zero and NaN with fewer than 2 pairs.
    With n categories the smallest attainable two-sided p is ``2 / 2**n``
    (0.125 for the 4 dev categories), so dev-only tests cannot be significant.
    """
    from scipy.stats import wilcoxon

    d = np.asarray([v for v in differences if np.isfinite(v)], dtype=np.float64)
    if d.size < 2:
        return float("nan")
    if np.allclose(d, 0.0):
        return 1.0
    return float(wilcoxon(d).pvalue)


def paired_comparison(
    baseline: Mapping[str, float],
    candidate: Mapping[str, float],
    n_boot: int = 10000,
    seed: int = 0,
) -> Dict[str, object]:
    """Compare two ``{category: value}`` maps on their shared categories.

    Differences are ``candidate - baseline`` (positive = candidate better for
    higher-is-better metrics).
    """
    shared = sorted(
        c for c in set(baseline) & set(candidate)
        if np.isfinite(baseline[c]) and np.isfinite(candidate[c])
    )
    diffs = np.asarray([candidate[c] - baseline[c] for c in shared], dtype=np.float64)
    if diffs.size == 0:
        return {"n_categories": 0, "categories": []}
    return {
        "n_categories": int(diffs.size),
        "categories": shared,
        "baseline_mean": float(np.mean([baseline[c] for c in shared])),
        "candidate_mean": float(np.mean([candidate[c] for c in shared])),
        "mean_diff": float(diffs.mean()),
        "median_diff": float(np.median(diffs)),
        "ci95": bootstrap_ci_mean(diffs, n_boot=n_boot, seed=seed),
        "wins": int((diffs > 0).sum()),
        "losses": int((diffs < 0).sum()),
        "ties": int((diffs == 0).sum()),
        "wilcoxon_p": wilcoxon_p(diffs),
        "per_category_diff": {c: float(d) for c, d in zip(shared, diffs)},
    }
