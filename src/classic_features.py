"""Classical texture and color patch descriptors for MVTec AD.

The descriptor combines several complementary hand-crafted representations:
    - Multi-radius uniform Local Binary Patterns (LBP).
    - Full Haralick GLCM properties at four orientations.
    - Histogram of Oriented Gradients (HOG) per patch.
    - Gabor filter-bank energy statistics.
    - HSV color moments.

All descriptors are computed on sliding windows to keep a patch-level
representation comparable to the deep feature grid.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
from skimage.color import rgb2hsv
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.filters import gabor


GLCM_PROPERTIES = [
    "contrast",
    "dissimilarity",
    "homogeneity",
    "energy",
    "correlation",
    "ASM",
]


def extract_classic_patch_descriptors(
    gray_img: np.ndarray,
    window_size: int = 28,
    stride: int = 14,
    glcm_levels: int = 64,
    lbp_points: int = 8,
    lbp_radii: Sequence[int] = (1, 2, 3),
    rgb_img: Optional[np.ndarray] = None,
    use_hog: bool = True,
    use_gabor: bool = True,
) -> np.ndarray:
    """Extract a rich classical descriptor for every sliding window.

    Args:
        gray_img: Grayscale image of shape (H, W), dtype uint8 in [0, 255].
        window_size: Square sliding-window size.
        stride: Sliding-window stride.
        glcm_levels: Quantization levels for the GLCM.
        lbp_points: Number of circular neighbours P for LBP.
        lbp_radii: Radii R for the multi-scale LBP histograms.
        rgb_img: Optional RGB image of shape (H, W, 3) for HSV color moments.
        use_hog: Whether to append per-patch HOG features.
        use_gabor: Whether to append Gabor filter-bank statistics.

    Returns:
        np.ndarray of shape (num_patches, D), dtype float32.
    """
    H, W = gray_img.shape
    gray_float = gray_img.astype(np.float32) / 255.0

    # Multi-radius uniform LBP maps (each has P + 2 bins).
    lbp_maps = [
        local_binary_pattern(gray_img, P=lbp_points, R=radius, method="uniform")
        for radius in lbp_radii
    ]
    num_lbp_bins = lbp_points + 2

    # Quantize the image for GLCM in a way that works for any level count.
    quantized = np.clip(
        (gray_img.astype(np.int32) * glcm_levels) // 256,
        0,
        glcm_levels - 1,
    ).astype(np.uint8)

    angles = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]

    # Gabor filter-bank magnitudes are computed once on the full image.
    gabor_maps: List[np.ndarray] = []
    if use_gabor:
        for frequency in (0.1, 0.25):
            for theta in angles:
                real, imag = gabor(gray_float, frequency=frequency, theta=theta)
                gabor_maps.append(np.hypot(real, imag))

    hsv_img = None
    if rgb_img is not None:
        hsv_img = rgb2hsv(rgb_img.astype(np.float32) / 255.0)

    cell = max(1, window_size // 2)
    patch_features: List[np.ndarray] = []

    for y in range(0, H - window_size + 1, stride):
        for x in range(0, W - window_size + 1, stride):
            features: List[float] = []

            # 1. Multi-radius LBP histograms.
            for lbp_map in lbp_maps:
                crop = lbp_map[y : y + window_size, x : x + window_size]
                hist, _ = np.histogram(
                    crop.ravel(),
                    bins=num_lbp_bins,
                    range=(0, num_lbp_bins),
                    density=True,
                )
                features.extend(hist.tolist())

            # 2. GLCM Haralick properties over four orientations.
            glcm_crop = quantized[y : y + window_size, x : x + window_size]
            glcm = graycomatrix(
                glcm_crop,
                distances=[1],
                angles=angles,
                levels=glcm_levels,
                symmetric=True,
                normed=True,
            )
            for prop in GLCM_PROPERTIES:
                values = graycoprops(glcm, prop)[0]
                values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
                features.extend(values.tolist())

            # 3. HOG on the patch.
            if use_hog:
                patch = gray_img[y : y + window_size, x : x + window_size]
                features.extend(
                    hog(
                        patch,
                        orientations=9,
                        pixels_per_cell=(cell, cell),
                        cells_per_block=(1, 1),
                        feature_vector=True,
                    ).tolist()
                )

            # 4. Gabor magnitude statistics (mean and std per filter).
            if use_gabor:
                for gabor_map in gabor_maps:
                    crop = gabor_map[y : y + window_size, x : x + window_size]
                    features.extend([float(crop.mean()), float(crop.std())])

            # 5. HSV color moments.
            if hsv_img is not None:
                crop = hsv_img[y : y + window_size, x : x + window_size].reshape(-1, 3)
                features.extend(crop.mean(axis=0).tolist())
                features.extend(crop.std(axis=0).tolist())

            patch_features.append(np.asarray(features, dtype=np.float32))

    if not patch_features:
        return np.zeros((0, 0), dtype=np.float32)
    return np.asarray(patch_features, dtype=np.float32)
