"""Shared test helpers: a tiny synthetic dataset with the MVTec AD folder layout.

The real dataset is licensed and not committed, so tests that need images build
a few procedurally generated ones in a temporary folder:

    <root>/<category>/train/good/*.png
    <root>/<category>/test/{good,<defect>}/*.png
    <root>/<category>/ground_truth/<defect>/<stem>_mask.png
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pytest
from PIL import Image


def _texture(rng: np.random.RandomState, size: int) -> np.ndarray:
    base = rng.normal(120, 18, (size, size, 3))
    stripes = 25 * np.sin(np.arange(size) / 3.0)[None, :, None]
    return np.clip(base + stripes, 0, 255)


def _object(rng: np.random.RandomState, size: int) -> np.ndarray:
    yy, xx = np.mgrid[:size, :size]
    r = np.sqrt((yy - size / 2) ** 2 + (xx - size / 2) ** 2)
    img = np.full((size, size, 3), 30.0)
    img[r < size * 0.35] = 180.0
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255)


def make_synthetic_mvtec(
    root: Path,
    categories: Dict[str, str] | None = None,
    n_train: int = 8,
    n_good: int = 4,
    defects: Sequence[str] = ("scratch", "hole"),
    n_per_defect: int = 3,
    size: int = 96,
    seed: int = 0,
) -> Path:
    """Write a small MVTec-like dataset; ``categories`` maps name -> 'texture'|'object'."""
    categories = categories or {"carpet": "texture", "bottle": "object"}
    rng = np.random.RandomState(seed)
    for cat, kind in categories.items():
        make = _texture if kind == "texture" else _object
        cat_dir = root / cat
        (cat_dir / "train" / "good").mkdir(parents=True, exist_ok=True)
        (cat_dir / "test" / "good").mkdir(parents=True, exist_ok=True)
        for i in range(n_train):
            Image.fromarray(make(rng, size).astype(np.uint8)).save(cat_dir / "train" / "good" / f"{i:03d}.png")
        for i in range(n_good):
            Image.fromarray(make(rng, size).astype(np.uint8)).save(cat_dir / "test" / "good" / f"{i:03d}.png")
        for d_idx, defect in enumerate(defects):
            (cat_dir / "test" / defect).mkdir(parents=True, exist_ok=True)
            (cat_dir / "ground_truth" / defect).mkdir(parents=True, exist_ok=True)
            for i in range(n_per_defect):
                img = make(rng, size)
                mask = np.zeros((size, size), dtype=np.uint8)
                side = int(size * (0.06 + 0.06 * i + 0.04 * d_idx))
                y0 = int(rng.randint(5, size - side - 5))
                x0 = int(rng.randint(5, size - side - 5))
                mask[y0:y0 + side, x0:x0 + side] = 255
                img[mask > 0] = 250.0
                Image.fromarray(img.astype(np.uint8)).save(cat_dir / "test" / defect / f"{i:03d}.png")
                Image.fromarray(mask).save(cat_dir / "ground_truth" / defect / f"{i:03d}_mask.png")
    return root


@pytest.fixture
def synthetic_mvtec(tmp_path: Path) -> Path:
    return make_synthetic_mvtec(tmp_path / "MVTecAD")
