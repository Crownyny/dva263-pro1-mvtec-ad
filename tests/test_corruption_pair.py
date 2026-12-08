"""Checks for mask-preserving test corruptions (``apply_corruption_pair``)."""
import numpy as np
import pytest
from PIL import Image

from src.corruption import (
    AVAILABLE_CORRUPTIONS,
    GEOMETRIC_CORRUPTIONS,
    apply_corruption,
    apply_corruption_pair,
)


def _image_and_mask(size: int = 96):
    """A textured RGB image with a bright square 'defect' and its mask."""
    rng = np.random.RandomState(0)
    array = (rng.rand(size, size, 3) * 80).astype(np.uint8)
    mask = np.zeros((size, size), dtype=np.float32)
    mask[30:50, 40:60] = 1.0
    array[mask > 0] = 255
    return Image.fromarray(array), mask


def test_geometric_names_are_registered():
    assert GEOMETRIC_CORRUPTIONS <= set(AVAILABLE_CORRUPTIONS)


@pytest.mark.parametrize("name", AVAILABLE_CORRUPTIONS)
@pytest.mark.parametrize("severity", [0.3, 0.6])
def test_image_matches_apply_corruption(name, severity):
    """Same rng state -> identical corrupted image as the image-only function."""
    img, mask = _image_and_mask()
    expected = apply_corruption(img, name, severity, np.random.RandomState(123))
    got, out_mask = apply_corruption_pair(img, mask, name, severity, np.random.RandomState(123))
    assert np.array_equal(np.asarray(expected), np.asarray(got))
    assert out_mask.shape == mask.shape
    assert set(np.unique(out_mask)) <= {0.0, 1.0}


@pytest.mark.parametrize("name", sorted(set(AVAILABLE_CORRUPTIONS) - GEOMETRIC_CORRUPTIONS))
def test_non_geometric_keep_mask(name):
    img, mask = _image_and_mask()
    _, out_mask = apply_corruption_pair(img, mask, name, 0.6, np.random.RandomState(1))
    assert np.array_equal(out_mask, mask)


@pytest.mark.parametrize("name", sorted(GEOMETRIC_CORRUPTIONS))
def test_geometric_mask_follows_defect(name):
    """The bright defect pixels and the transformed mask must stay aligned."""
    img, mask = _image_and_mask()
    out_img, out_mask = apply_corruption_pair(img, mask, name, 0.6, np.random.RandomState(7))
    gray = np.asarray(out_img.convert("L"), dtype=np.float32)
    inside = gray[out_mask > 0]
    outside = gray[out_mask == 0]
    assert inside.size > 0
    # Interpolation blurs the border, but the interior of the moved mask must be
    # the bright defect and the background must stay dark on average.
    assert np.median(inside) > 200
    assert outside.mean() < 80


def test_translate_shifts_mask_by_image_shift():
    img, mask = _image_and_mask()
    rng_state = np.random.RandomState(11)
    out_img, out_mask = apply_corruption_pair(img, mask, "translate", 0.6, rng_state)
    # recompute the shift with the same draw order
    rng = np.random.RandomState(11)
    max_shift = 0.02 + 0.12 * 0.6
    dx = int(rng.uniform(-max_shift, max_shift) * img.size[0])
    dy = int(rng.uniform(-max_shift, max_shift) * img.size[1])
    ys, xs = np.nonzero(out_mask)
    assert ys.min() == 30 - dy and xs.min() == 40 - dx
