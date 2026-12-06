"""Detector families for one-class anomaly detection.

The classes share a common interface:
    score(patches) -> (image_score, patch_scores)

This keeps the comparison fair: the same features and the same scoring
contract are used across detector families.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


class KNNBank:
    """1-NN memory bank with chunked Euclidean distance queries."""

    def __init__(self, features: torch.Tensor, device: Optional[torch.device] = None):
        self.device = device or features.device
        self.features = features.to(self.device).float()
        self.num_samples, self.dim = self.features.shape
        self.M_norm_sq = (self.features ** 2).sum(dim=1)

    @torch.no_grad()
    def score(self, patches: torch.Tensor, chunk_size: int = 25000):
        p = patches.to(self.device).float()
        p_norm_sq = (p ** 2).sum(dim=1, keepdim=True)
        min_sq = torch.full((p.shape[0],), float("inf"), device=self.device)

        for i in range(0, self.num_samples, chunk_size):
            m = self.features[i:i + chunk_size]
            m_norm = self.M_norm_sq[i:i + chunk_size].unsqueeze(0)
            dot = torch.mm(p, m.t())
            sq = p_norm_sq + m_norm - 2.0 * dot
            min_sq = torch.minimum(min_sq, sq.min(dim=1).values)

        scores = torch.sqrt(torch.clamp(min_sq, min=0.0))
        return float(scores.max().item()), scores.cpu().numpy()

    def memory_bytes(self) -> int:
        return self.features.element_size() * self.features.nelement()


def greedy_k_center(
    features: torch.Tensor,
    coreset_size: int,
    max_candidates: int = 10000,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Greedy k-center coreset selection (PatchCore-style)."""
    device = device or features.device
    num_samples = features.shape[0]
    rng = np.random.RandomState(seed)

    if num_samples > max_candidates:
        indices = rng.choice(num_samples, max_candidates, replace=False)
        candidates = features[indices]
    else:
        candidates = features

    candidates = candidates.to(device).float()
    m = candidates.shape[0]
    k = min(coreset_size, m)
    first = int(rng.randint(m))
    centers = [first]
    min_dist = torch.cdist(candidates, candidates[first:first + 1]).squeeze(1) ** 2

    for _ in range(1, k):
        nxt = int(torch.argmax(min_dist))
        centers.append(nxt)
        dist = torch.cdist(candidates, candidates[nxt:nxt + 1]).squeeze(1) ** 2
        min_dist = torch.minimum(min_dist, dist)

    return candidates[centers].cpu()


class MahalanobisDetector:
    """Global Gaussian detector with a regularized covariance."""

    def __init__(
        self,
        features: torch.Tensor,
        reg: float = 1e-4,
        device: Optional[torch.device] = None,
    ):
        self.device = device or features.device
        x = features.to(self.device).float()
        self.mean = x.mean(dim=0)
        centered = x - self.mean
        cov = (centered.t() @ centered) / max(1, x.shape[0] - 1)
        dim = cov.shape[0]
        eye = torch.eye(dim, device=self.device)
        cov = cov + reg * (torch.trace(cov) / dim) * eye
        self.inv_cov = torch.linalg.inv(cov)

    @torch.no_grad()
    def score(self, patches: torch.Tensor):
        p = patches.to(self.device).float()
        diff = p - self.mean
        dist = torch.einsum("nd,dd,nd->n", diff, self.inv_cov, diff)
        dist = torch.clamp(dist, min=0.0)
        return float(dist.max().item()), dist.cpu().numpy()

    def memory_bytes(self) -> int:
        return self.inv_cov.element_size() * self.inv_cov.nelement()


class StaticTemplateDetector:
    """Training-free-style rule: deviation from the normal mean image."""

    def __init__(self, train_images):
        stack = np.stack(
            [np.asarray(image, dtype=np.float32) for image in train_images],
            axis=0,
        )
        self.mean = stack.mean(axis=0)
        self.std = stack.std(axis=0) + 1e-3

    def score(self, image: np.ndarray):
        from scipy.ndimage import gaussian_filter

        z = np.abs(np.asarray(image, dtype=np.float32) - self.mean) / self.std
        z = gaussian_filter(z, sigma=1.0)
        return float(z.max()), z.astype(np.float32)

    def memory_bytes(self) -> int:
        return self.mean.nbytes + self.std.nbytes


class GlobalAnomalyDetector:
    """Image-level OCSVM / IsolationForest on global image features."""

    def __init__(self, train_features: np.ndarray, method: str = "ocsvm", seed: int = 42):
        from sklearn.ensemble import IsolationForest
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import OneClassSVM

        self.scaler = StandardScaler().fit(train_features)
        x = self.scaler.transform(train_features)

        if method == "ocsvm":
            self.model = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(x)
        elif method == "iforest":
            self.model = IsolationForest(
                n_estimators=200,
                contamination=0.05,
                random_state=seed,
            ).fit(x)
        else:
            raise ValueError(f"Unknown global detector: {method}")

    def score(self, features: np.ndarray):
        x = self.scaler.transform(features)
        return -self.model.decision_function(x)


def global_features(patch_list) -> np.ndarray:
    """Mean + max pooling of patch features per image."""
    pooled = []
    for patches in patch_list:
        array = np.asarray(patches, dtype=np.float32)
        pooled.append(np.concatenate([array.mean(axis=0), array.max(axis=0)]))
    return np.stack(pooled)
