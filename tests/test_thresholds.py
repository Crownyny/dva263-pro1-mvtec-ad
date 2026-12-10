"""Tests for leakage-free threshold selection and thresholded metrics."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.thresholds import (
    balanced_accuracy_at_threshold,
    f1_at_threshold,
    oracle_f1,
    percentile_threshold,
)


def test_percentile_threshold_bounds():
    scores = list(range(100))
    thr = percentile_threshold(scores, 99.0)
    assert min(scores) <= thr <= max(scores)


def test_perfect_separation():
    y = [0, 0, 1, 1]
    scores = [0.0, 1.0, 2.0, 3.0]
    f1 = f1_at_threshold(y, scores, threshold=1.5)
    assert abs(f1["f1"] - 1.0) < 1e-9
    assert abs(balanced_accuracy_at_threshold(y, scores, threshold=1.5) - 1.0) < 1e-9


def test_threshold_too_high():
    y = [0, 0, 1, 1]
    scores = [0.0, 1.0, 2.0, 3.0]
    f1 = f1_at_threshold(y, scores, threshold=10.0)
    assert f1["f1"] == 0.0 and f1["recall"] == 0.0


def test_oracle_f1_upper_bound():
    y = [0, 0, 1, 1]
    scores = [0.0, 1.0, 2.0, 3.0]
    assert abs(oracle_f1(y, scores)["f1"] - 1.0) < 1e-9
