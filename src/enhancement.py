"""Deterministic image enhancement / restoration preprocessings.

These steps model a preprocessing station that tries to recover a usable image
from a degraded acquisition: denoise, local contrast enhancement (CLAHE),
sharpening, gamma correction, and auto-contrast.

The functions operate on PIL RGB images and are applied identically to train
and test images, so they do not introduce label leakage.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from skimage.color import lab2rgb, rgb2lab
from skimage.exposure import equalize_adapthist
from skimage.restoration import denoise_bilateral


AVAILABLE_STEPS = ["denoise", "clahe", "unsharp", "gamma", "autocontrast"]


def denoise(img: Image.Image, strength: float = 0.5) -> Image.Image:
    """Edge-preserving bilateral denoising."""
    array = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    filtered = denoise_bilateral(
        array,
        sigma_color=0.03 + 0.10 * float(strength),
        sigma_spatial=2,
        channel_axis=-1,
    )
    return Image.fromarray(np.clip(filtered * 255.0, 0, 255).astype(np.uint8))


def clahe(img: Image.Image, clip_limit: float = 0.02) -> Image.Image:
    """Contrast-limited adaptive histogram equalization on the LAB lightness."""
    array = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    lab = rgb2lab(array)
    lab[..., 0] = equalize_adapthist(lab[..., 0] / 100.0, clip_limit=float(clip_limit)) * 100.0
    rgb = lab2rgb(lab)
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))


def unsharp(img: Image.Image, radius: float = 1.0, amount: float = 1.0) -> Image.Image:
    """Unsharp-mask sharpening."""
    return img.filter(
        ImageFilter.UnsharpMask(
            radius=float(radius),
            percent=int(amount * 100),
            threshold=3,
        )
    )


def gamma(img: Image.Image, gamma_value: float = 1.0) -> Image.Image:
    """Gamma correction for exposure normalization."""
    array = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    array = np.power(np.clip(array, 0.0, 1.0), float(gamma_value)) * 255.0
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))


def autocontrast(img: Image.Image) -> Image.Image:
    """Stretch the intensity range to the full [0, 255] range."""
    return ImageOps.autocontrast(img.convert("RGB"))


def apply_preprocess_steps(
    img: Image.Image,
    steps: Sequence[str],
) -> Image.Image:
    """Apply a named chain of restoration steps in order."""
    for step in steps:
        if step == "denoise":
            img = denoise(img)
        elif step == "clahe":
            img = clahe(img)
        elif step == "unsharp":
            img = unsharp(img)
        elif step == "gamma":
            img = gamma(img)
        elif step == "autocontrast":
            img = autocontrast(img)
        else:
            raise ValueError(f"Unknown preprocessing step: {step}")
    return img
