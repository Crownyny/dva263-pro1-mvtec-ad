"""Combined acquisition scenarios for industrial robustness evaluation.

Each scenario is a list of (kind, corruption, severity) tuples:
    - kind == "image": photometric/optical corruption applied to the image only.
    - kind == "pair":  geometric corruption applied to image and mask together.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from src.corruption import (
    _perspective_coeffs,
    apply_corruption,
    perspective,
    perspective_pair,
    rotate_pair,
    small_rotation,
    translate,
    translate_pair,
    zoom_crop,
    zoom_crop_pair,
)


Scenario = List[Tuple[str, str, float]]

SCENARIOS: Dict[str, Scenario] = {
    "baseline": [],
    "photometric": [
        ("image", "brightness", 0.6),
        ("image", "contrast", 0.6),
    ],
    "optical_sensor": [
        ("image", "gaussian_blur", 0.4),
        ("image", "gaussian_noise", 0.4),
    ],
    "geometric": [
        ("pair", "rotation", 0.4),
        ("pair", "translate", 0.4),
        ("pair", "zoom_crop", 0.3),
    ],
    "mixed_moderate": [
        ("image", "brightness", 0.5),
        ("image", "gaussian_blur", 0.35),
        ("pair", "translate", 0.35),
    ],
    "stress_severe": [
        ("image", "brightness", 0.9),
        ("image", "motion_blur", 0.8),
        ("pair", "perspective", 0.5),
    ],
}


def apply_scenario(img: Image.Image, scenario: Scenario, seed: int = 0) -> Image.Image:
    """Apply a scenario to an image only (for visualization)."""
    rng = np.random.RandomState(seed)
    for kind, name, severity in scenario:
        s = float(severity)
        if kind == "image":
            img = apply_corruption(img, name, s, rng)
        elif name == "rotation":
            img = small_rotation(img, angle=rng.uniform(-12 * s, 12 * s))
        elif name == "translate":
            img = translate(img, max_shift=0.02 + 0.12 * s, rng=rng)
        elif name == "zoom_crop":
            img = zoom_crop(img, zoom=1.0 + 0.35 * s)
        elif name == "perspective":
            img = perspective(img, distortion=0.02 + 0.12 * s, rng=rng)
        else:
            raise ValueError(f"Unknown pair corruption: {name}")
    return img


def apply_scenario_pair(
    img: Image.Image,
    mask: np.ndarray,
    scenario: Scenario,
    seed: int = 0,
):
    """Apply a scenario to an image and its mask, sharing geometric parameters."""
    rng = np.random.RandomState(seed)
    for kind, name, severity in scenario:
        s = float(severity)
        if kind == "image":
            img = apply_corruption(img, name, s, rng)
            continue

        if name == "rotation":
            img, mask = rotate_pair(img, mask, angle=rng.uniform(-12 * s, 12 * s))
        elif name == "translate":
            width, height = img.size
            shift = 0.02 + 0.12 * s
            dx = int(rng.uniform(-shift, shift) * width)
            dy = int(rng.uniform(-shift, shift) * height)
            img, mask = translate_pair(img, mask, dx, dy)
        elif name == "zoom_crop":
            img, mask = zoom_crop_pair(img, mask, zoom=1.0 + 0.35 * s)
        elif name == "perspective":
            width, height = img.size
            d = 0.02 + 0.12 * s
            destination = [
                (rng.uniform(0, d) * width, rng.uniform(0, d) * height),
                (width - rng.uniform(0, d) * width, rng.uniform(0, d) * height),
                (width - rng.uniform(0, d) * width, height - rng.uniform(0, d) * height),
                (rng.uniform(0, d) * width, height - rng.uniform(0, d) * height),
            ]
            source = [(0, 0), (width, 0), (width, height), (0, height)]
            coeffs = _perspective_coeffs(destination, source)
            img, mask = perspective_pair(img, mask, coeffs)
        else:
            raise ValueError(f"Unknown pair corruption: {name}")

    return img, mask
