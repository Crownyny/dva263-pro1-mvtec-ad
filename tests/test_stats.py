"""Checks for the paired statistics used to compare configurations."""
import math

import numpy as np

from src.stats import bootstrap_ci_mean, holm_adjust, paired_comparison, wilcoxon_p


def test_holm_matches_hand_computation():
    # sorted p: 0.01, 0.02, 0.04 with m=3 -> 0.03, 0.04, 0.04 (monotone)
    adjusted = holm_adjust([0.04, 0.01, 0.02])
    assert np.allclose(adjusted, [0.04, 0.03, 0.04])


def test_holm_caps_at_one_and_keeps_nan():
    adjusted = holm_adjust([0.6, float("nan"), 0.5])
    assert adjusted[0] == 1.0 and adjusted[2] == 1.0
    assert math.isnan(adjusted[1])


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    a = bootstrap_ci_mean(values, n_boot=2000, seed=3)
    b = bootstrap_ci_mean(values, n_boot=2000, seed=3)
    assert a == b
    assert a["low"] <= 0.3 <= a["high"]


def test_wilcoxon_edge_cases():
    assert wilcoxon_p([0.0, 0.0, 0.0]) == 1.0
    assert math.isnan(wilcoxon_p([0.1]))
    # four categories, all positive -> the smallest attainable two-sided p
    assert np.isclose(wilcoxon_p([0.1, 0.2, 0.3, 0.4]), 0.125)


def test_paired_comparison_uses_shared_categories_only():
    base = {"a": 0.5, "b": 0.6, "c": 0.7}
    cand = {"a": 0.6, "b": 0.6, "d": 0.9}
    res = paired_comparison(base, cand, n_boot=500)
    assert res["categories"] == ["a", "b"]
    assert np.isclose(res["mean_diff"], 0.05)
    assert (res["wins"], res["losses"], res["ties"]) == (1, 0, 1)
