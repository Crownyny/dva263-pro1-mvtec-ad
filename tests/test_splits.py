"""Tests for deterministic train/validation splitting."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from src.splits import train_val_indices


def test_disjoint_and_cover_all():
    train, val = train_val_indices(10, val_ratio=0.2, seed=42)
    assert len(train) == 8 and len(val) == 2
    assert set(train).isdisjoint(set(val))
    assert set(train).union(set(val)) == set(range(10))


def test_deterministic():
    a = train_val_indices(25, 0.3, seed=7)
    b = train_val_indices(25, 0.3, seed=7)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_min_one_each():
    train, val = train_val_indices(2, 0.5, seed=0)
    assert len(train) >= 1 and len(val) >= 1


def test_invalid_ratio():
    try:
        train_val_indices(10, 1.0, seed=0)
    except ValueError:
        return
    raise AssertionError("val_ratio=1.0 should raise")
