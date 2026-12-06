import torch
import numpy as np
from typing import Tuple, Optional
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

class MemoryBank:
    """
    Memory bank of normal training patch representations.
    Supports GPU-accelerated chunked 1-NN Euclidean distance queries.
    """
    def __init__(self, features: torch.Tensor, device: Optional[torch.device] = None):
        """
        Args:
            features: Tensor of shape (N, D) representing training normal patches.
            device: Target device (GPU if available, else CPU).
        """
        if device is None:
            self.device = features.device
        else:
            self.device = device
            
        self.features = features.to(self.device).float()
        self.num_samples, self.dim = self.features.shape
        # Precompute squared norms: (N,)
        self.M_norm_sq = (self.features ** 2).sum(dim=1)

    @torch.no_grad()
    def score_test_image(
        self,
        test_patches: torch.Tensor,
        chunk_size: int = 25000,
    ) -> Tuple[float, torch.Tensor]:
        """
        Computes the anomaly score for a test image:
          s(p_j) = min_{m in M} ||p_j - m||_2
          S(Image) = max_j s(p_j)
          
        Args:
            test_patches: Tensor of shape (num_patches, D)
            chunk_size: Sub-batch size of memory bank to prevent high GPU VRAM usage.
            
        Returns:
            image_score: float (max anomaly distance across patches)
            patch_scores: Tensor of shape (num_patches,) with individual patch scores.
        """
        P = test_patches.to(self.device).float()
        num_patches = P.shape[0]
        
        P_norm_sq = (P ** 2).sum(dim=1, keepdim=True)  # (num_patches, 1)
        min_sq_dist = torch.full((num_patches,), float("inf"), device=self.device)
        
        for i in range(0, self.num_samples, chunk_size):
            M_chunk = self.features[i : i + chunk_size]
            M_norm_chunk = self.M_norm_sq[i : i + chunk_size].unsqueeze(0)
            
            # Efficient dot product P @ M_chunk.T -> (num_patches, chunk_size)
            dot = torch.mm(P, M_chunk.t())
            
            # ||p - m||^2 = ||p||^2 + ||m||^2 - 2 p.m
            sq_dist = P_norm_sq + M_norm_chunk - 2 * dot
            
            chunk_min = sq_dist.min(dim=1).values
            min_sq_dist = torch.minimum(min_sq_dist, chunk_min)
            
        patch_scores = torch.sqrt(torch.clamp(min_sq_dist, min=0.0))
        image_score = patch_scores.max().item()
        return image_score, patch_scores.cpu()


def fit_pca_reducer(
    train_patches: np.ndarray,
    n_components: int = 128,
    max_fit_samples: int = 50000,
    random_state: int = 42,
) -> Tuple[PCA, np.ndarray]:
    """
    Fits PCA strictly on normal training patches and transforms them.
    
    Args:
        train_patches: Array of shape (N, D)
        n_components: Target dimensionality (e.g. 128 or 64)
        max_fit_samples: Maximum number of subsampled normal patches to fit PCA fast.
        random_state: Seed for reproducibility.
        
    Returns:
        pca: Fitted PCA object
        train_reduced: Array of shape (N, n_components)
    """
    pca = PCA(n_components=n_components, random_state=random_state)
    
    num_samples = len(train_patches)
    if num_samples > max_fit_samples:
        rng = np.random.RandomState(random_state)
        indices = rng.choice(num_samples, size=max_fit_samples, replace=False)
        pca.fit(train_patches[indices])
    else:
        pca.fit(train_patches)
        
    train_reduced = pca.transform(train_patches)
    return pca, train_reduced
