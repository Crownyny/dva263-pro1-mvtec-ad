"""Equivalence checks for batched deep extraction (``DeepExtractor.extract_many``).

Batching exists purely as a speed optimisation for cross-validation, where the
patch features of a category are extracted once per seed and reused across
folds. That is only sound if batch composition does not change the features.
The backbone is frozen and in eval mode, so batch normalisation uses running
statistics and each image is processed independently; these tests pin that
property down instead of assuming it.

CPU-only on purpose: the test suite must run without a GPU.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.adapters import DeepExtractor

# The module-scoped fixture loads the ImageNet backbone, fetched on first use.
pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def extractor() -> DeepExtractor:
    """One shared backbone: loading the weights per test would dominate the runtime."""
    return DeepExtractor(device=torch.device("cpu"), layers=("layer2", "layer3"), scales=(1.0,))


def _samples(n: int = 3, size: int = 128, seed: int = 0):
    """Synthetic samples in the same dict shape the dataset produces."""
    generator = torch.Generator().manual_seed(seed)
    return [{"deep_tensor": torch.rand(3, size, size, generator=generator)} for _ in range(n)]


def test_extract_many_matches_extract_one(extractor: DeepExtractor):
    samples = _samples()
    per_sample = [extractor.extract_one(s) for s in samples]
    batched = extractor.extract_many(samples, stack=False)
    assert len(batched) == len(per_sample)
    for expected, got in zip(per_sample, batched):
        assert got.shape == expected.shape
        np.testing.assert_allclose(got, expected, atol=1e-5, rtol=0)


def test_stack_true_is_vstack_of_per_sample(extractor: DeepExtractor):
    samples = _samples()
    per_sample = [extractor.extract_one(s) for s in samples]
    stacked = extractor.extract_many(samples, stack=True)
    np.testing.assert_allclose(stacked, np.vstack(per_sample), atol=1e-5, rtol=0)


def test_batch_size_does_not_change_features(extractor: DeepExtractor):
    """A different batch split must not alter the output (eval-mode guarantee)."""
    samples = _samples(n=3)
    one_at_a_time = extractor.extract_many(samples, stack=True, batch_size=1)
    together = extractor.extract_many(samples, stack=True, batch_size=3)
    np.testing.assert_allclose(together, one_at_a_time, atol=1e-5, rtol=0)


def test_empty_input_is_handled(extractor: DeepExtractor):
    assert extractor.extract_many([], stack=False) == []
    assert extractor.extract_many([], stack=True).shape == (0, extractor.output_dim)
