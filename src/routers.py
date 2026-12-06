"""Category routers (framing E / professor recommendation R6).

A router maps an image to a product category so the image can be dispatched to
that category's detector (two-stage pipeline). It uses only category labels
(metadata), never defect labels, so it introduces no one-class leakage.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

import numpy as np


class NearestCentroidRouter:
    """Cheap nearest-centroid router over pooled features.

    The extractor must implement ``extract_one(sample) -> np.ndarray`` (any
    ``FeatureExtractor`` from ``src.ports``). Pooling is the mean over patches.
    """

    def __init__(self, extractor, n_jobs: int = 8):
        self.extractor = extractor
        self.n_jobs = int(n_jobs)
        self.centroids: Dict[str, np.ndarray] = {}
        self.classes_: list = []

    def _pool(self, sample: Any) -> np.ndarray:
        patches = np.asarray(self.extractor.extract_one(sample), dtype=np.float32)
        if patches.ndim == 1:
            return patches
        return patches.mean(axis=0)

    def _pool_many(self, samples: Sequence[Any]) -> np.ndarray:
        if hasattr(self.extractor, "extract_many"):
            patch_list = self.extractor.extract_many(list(samples), n_jobs=self.n_jobs, stack=False)
        else:
            patch_list = [self.extractor.extract_one(s) for s in samples]
        pooled = []
        for patches in patch_list:
            arr = np.asarray(patches, dtype=np.float32)
            pooled.append(arr if arr.ndim == 1 else arr.mean(axis=0))
        return np.vstack(pooled)

    def fit(self, images_by_category: Dict[str, Sequence[Any]]) -> "NearestCentroidRouter":
        self.classes_ = sorted(images_by_category)
        for category in self.classes_:
            feats = self._pool_many(images_by_category[category])
            self.centroids[category] = feats.mean(axis=0)
        return self

    def predict_pooled(self, pooled: np.ndarray) -> str:
        if not self.centroids:
            raise RuntimeError("NearestCentroidRouter.predict called before fit")
        z = np.asarray(pooled, dtype=np.float32)
        return min(self.classes_, key=lambda c: float(np.linalg.norm(z - self.centroids[c])))

    def predict(self, sample: Any) -> str:
        return self.predict_pooled(self._pool(sample))
