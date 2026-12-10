"""Adapters that adapt existing implementations to the ports.

This module is *additive*: it does not change any existing behaviour. It wraps
the current functions/classes so a ``Pipeline`` (``src/pipeline.py``) can compose
them, and so future framings (D/E) can swap one piece without touching the core.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from src.classic_features import extract_classic_patch_descriptors
from src.deep_features import DeepFeatureExtractor
from src.detectors import KNNBank, greedy_k_center
from src.memory_bank import fit_pca_reducer


# --------------------------------------------------------------------------- #
# Reducers (framing C)
# --------------------------------------------------------------------------- #
class IdentityReducer:
    """No-op reducer: keeps the raw feature dimensionality."""

    def fit_transform(self, train_patches: np.ndarray) -> np.ndarray:
        return np.asarray(train_patches, dtype=np.float32)

    def transform(self, patches: np.ndarray) -> np.ndarray:
        return np.asarray(patches, dtype=np.float32)


class StandardizeReducer:
    """Per-feature standardisation fitted on normal training patches only."""

    def __init__(self):
        self.scaler = None

    def fit_transform(self, train_patches: np.ndarray) -> np.ndarray:
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler().fit(np.asarray(train_patches, dtype=np.float32))
        return self.scaler.transform(np.asarray(train_patches, dtype=np.float32))

    def transform(self, patches: np.ndarray) -> np.ndarray:
        if self.scaler is None:
            raise RuntimeError("StandardizeReducer.transform called before fit_transform")
        return self.scaler.transform(np.asarray(patches, dtype=np.float32))


class PCAReducer:
    """PCA fitted on normal training patches only (leakage-free)."""

    def __init__(
        self,
        n_components: int = 128,
        max_fit_samples: int = 50000,
        random_state: int = 42,
    ):
        self.n_components = int(n_components)
        self.max_fit_samples = int(max_fit_samples)
        self.random_state = int(random_state)
        self.pca = None

    def fit_transform(self, train_patches: np.ndarray) -> np.ndarray:
        self.pca, reduced = fit_pca_reducer(
            np.asarray(train_patches, dtype=np.float32),
            n_components=self.n_components,
            max_fit_samples=self.max_fit_samples,
            random_state=self.random_state,
        )
        return reduced

    def transform(self, patches: np.ndarray) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("PCAReducer.transform called before fit_transform")
        return self.pca.transform(np.asarray(patches, dtype=np.float32))


# --------------------------------------------------------------------------- #
# Feature extractors (framings A and D)
# --------------------------------------------------------------------------- #
class ClassicalExtractor:
    """Wraps ``extract_classic_patch_descriptors`` as a ``FeatureExtractor``."""

    name = "classic"

    def __init__(
        self,
        window_size: int = 28,
        stride: int = 14,
        glcm_levels: int = 64,
        lbp_points: int = 8,
        lbp_radii: Sequence[int] = (1, 2, 3),
        use_hog: bool = True,
        use_gabor: bool = True,
    ):
        self.kwargs: Dict[str, Any] = dict(
            window_size=window_size,
            stride=stride,
            glcm_levels=glcm_levels,
            lbp_points=lbp_points,
            lbp_radii=tuple(lbp_radii),
            use_hog=use_hog,
            use_gabor=use_gabor,
        )

    def extract_one(self, sample: Any) -> np.ndarray:
        gray = sample["classic_gray"] if isinstance(sample, dict) else sample
        rgb = sample.get("classic_rgb") if isinstance(sample, dict) else None
        return extract_classic_patch_descriptors(gray, rgb_img=rgb, **self.kwargs)

    def extract_many(self, samples: Sequence[Any], n_jobs: int = 8, stack: bool = True):
        """Parallel extraction (joblib). ``stack=False`` returns a per-sample list."""
        from joblib import Parallel, delayed

        results = Parallel(n_jobs=n_jobs)(delayed(self.extract_one)(s) for s in samples)
        return np.vstack(results) if stack else results


class DeepExtractor:
    """Wraps ``DeepFeatureExtractor`` as a ``FeatureExtractor`` (framing A/D)."""

    name = "deep"

    def __init__(
        self,
        device: Optional[torch.device] = None,
        layers: Sequence[str] = ("layer2", "layer3"),
        scales: Sequence[float] = (1.0,),
        use_neighborhood_pooling: bool = True,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = DeepFeatureExtractor(
            device=self.device,
            use_neighborhood_pooling=use_neighborhood_pooling,
            layers=tuple(layers),
            scales=tuple(scales),
        )
        self.output_dim = int(self.model.output_dim)

    @torch.no_grad()
    def extract_batch(self, tensor: torch.Tensor) -> np.ndarray:
        out = self.model(tensor.to(self.device))
        return out.reshape(out.shape[0], -1, self.output_dim).cpu().numpy()

    @torch.no_grad()
    def extract_one(self, sample: Any) -> np.ndarray:
        tensor = sample["deep_tensor"] if isinstance(sample, dict) else sample
        if tensor.dim() == 3:  # (C, H, W) -> (1, C, H, W)
            tensor = tensor.unsqueeze(0)
        out = self.model(tensor.to(self.device))
        return out[0].reshape(-1, self.output_dim).cpu().numpy()

    @torch.no_grad()
    def extract_many(
        self,
        samples: Sequence[Any],
        n_jobs: int = 1,
        stack: bool = True,
        batch_size: int = 16,
    ):
        """Batched extraction on the device.

        ``n_jobs`` is accepted for API parity with :class:`ClassicalExtractor` and
        deliberately ignored: batching already saturates the GPU, and a joblib
        pool would replicate the backbone once per worker (out-of-memory on a
        6 GB card). The frozen backbone runs in eval mode, so batch composition
        does not change the result; see ``tests/test_deep_batching.py``.
        """
        if len(samples) == 0:
            empty = np.zeros((0, 0, self.output_dim), dtype=np.float32)
            if stack:
                return empty.reshape(-1, self.output_dim)
            return []

        tensors = []
        for sample in samples:
            tensor = sample["deep_tensor"] if isinstance(sample, dict) else sample
            if tensor.dim() == 3:  # (C, H, W) -> (H, W, C) friendly batch entry
                tensor = tensor.unsqueeze(0)
            tensors.append(tensor[0])

        chunks = []
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[start : start + batch_size]).to(self.device)
            out = self.model(batch)
            chunks.append(out.reshape(out.shape[0], -1, self.output_dim).cpu().numpy())

        array = np.concatenate(chunks, axis=0)
        if stack:
            # Match ClassicalExtractor: (num_samples * num_patches, dim), which is
            # what Pipeline.fit/reducers expect.
            return array.reshape(-1, self.output_dim)
        return list(array)


# --------------------------------------------------------------------------- #
# Detectors (framings B/E) — KNNBank and MahalanobisDetector already conform;
# this adds a coreset variant (framing C).
# --------------------------------------------------------------------------- #
class CoresetKNN:
    """PatchCore-style k-center coreset followed by 1-NN scoring."""

    def __init__(
        self,
        features: torch.Tensor,
        coreset_size: int = 2000,
        max_candidates: int = 10000,
        seed: int = 42,
        device: Optional[torch.device] = None,
    ):
        coreset = greedy_k_center(
            features,
            coreset_size=int(coreset_size),
            max_candidates=int(max_candidates),
            seed=int(seed),
            device=device,
        )
        self.bank = KNNBank(coreset, device=device)

    def score(self, patches: torch.Tensor):
        return self.bank.score(patches)

    def memory_bytes(self) -> int:
        return self.bank.memory_bytes()
