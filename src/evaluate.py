import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

from src.dataset import MVTecDataset
from src.classic_features import extract_classic_patch_descriptors
from src.deep_features import DeepFeatureExtractor
from src.memory_bank import MemoryBank, fit_pca_reducer
from src.metrics import (
    aupro,
    f1_at_best_threshold,
    per_defect_type_auroc,
    pixel_auroc,
    upsample_score_map,
)


def _grid_from_len(num_patches: int) -> Tuple[int, int]:
    """Infer a square patch grid from the number of patch vectors."""
    side = int(round(np.sqrt(num_patches)))
    if side * side != num_patches:
        raise ValueError(f"Patch score count {num_patches} is not a perfect square")
    return side, side


def _worker_init_fn(worker_id: int) -> None:
    """Seed DataLoader workers for reproducible train-time augmentation."""
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def _attach_evaluation_metrics(
    entry: Dict[str, Any],
    y_true: List[int],
    scores: List[float],
    defect_types: List[str],
    patch_scores: Optional[List[np.ndarray]],
    masks: Optional[List[np.ndarray]],
    compute_pixel_metrics: bool,
    out_hw: Tuple[int, int],
    aupro_fpr_limit: float,
    aupro_thresholds: int,
) -> Dict[str, Any]:
    """Attach thresholded, per-defect and pixel-level metrics to a model entry."""
    entry["f1"] = f1_at_best_threshold(y_true, scores)
    entry["per_defect_auroc"] = per_defect_type_auroc(y_true, scores, defect_types)

    if compute_pixel_metrics and patch_scores is not None and masks is not None:
        try:
            score_maps = [
                upsample_score_map(
                    np.asarray(patch, dtype=np.float32),
                    _grid_from_len(len(patch)),
                    out_hw,
                )
                for patch in patch_scores
            ]
            entry["pixel_auroc"] = float(pixel_auroc(score_maps, masks))
            entry["aupro"] = float(
                aupro(
                    score_maps,
                    masks,
                    fpr_limit=aupro_fpr_limit,
                    n_thresholds=aupro_thresholds,
                )
            )
        except Exception as exc:  # defensive: never break the whole run
            entry["pixel_auroc"] = float("nan")
            entry["aupro"] = float("nan")
            entry["pixel_metrics_error"] = str(exc)
    return entry


def evaluate_category(
    dataset_root: str,
    category: str,
    device: torch.device,
    pca_dims: List[int] = [128, 64],
    n_jobs: int = 8,
    compute_pixel_metrics: bool = True,
    aupro_fpr_limit: float = 0.3,
    aupro_thresholds: int = 50,
    seed: int = 42,
    resize_size: int = 256,
    crop_size: int = 224,
    letterbox: bool = False,
    augment: bool = False,
    augment_profile: str = "standard",
    augment_strength: float = 0.5,
    augmentation_policy: str = "global",
    preprocess_steps: Sequence[str] = (),
    deep_scales: Sequence[float] = (1.0,),
    deep_layers: Sequence[str] = ("layer2", "layer3"),
    classic_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates Classic (LBP+GLCM+HOG+Gabor+color), Deep WideResNet-50-2, and
    PCA-reduced deep features on a specified MVTec AD category.
    """
    classic_kwargs = dict(classic_kwargs or {})

    print(f"\n{'='*70}")
    print(f"  RUNNING ANOMALY DETECTION PIPELINE: Category = {category.upper()}")
    print(f"{'='*70}")

    # 1. Load datasets with the configured preprocessing.
    train_ds = MVTecDataset(
        dataset_root,
        category,
        split="train",
        resize_size=resize_size,
        crop_size=crop_size,
        letterbox=letterbox,
        augment=augment,
        augment_profile=augment_profile,
        augment_strength=augment_strength,
        augmentation_policy=augmentation_policy,
        preprocess_steps=preprocess_steps,
        seed=seed,
    )
    test_ds = MVTecDataset(
        dataset_root,
        category,
        split="test",
        resize_size=resize_size,
        crop_size=crop_size,
        letterbox=letterbox,
        augment=False,
        augment_profile=augment_profile,
        augment_strength=augment_strength,
        augmentation_policy=augmentation_policy,
        preprocess_steps=preprocess_steps,
        seed=seed,
    )

    y_test_true = np.array([item["label"] for item in test_ds.samples])
    defect_types = [item["defect_type"] for item in test_ds.samples]
    num_normal_test = int(np.sum(y_test_true == 0))
    num_anomaly_test = int(np.sum(y_test_true == 1))

    print(f"Dataset split for '{category}':")
    print(f"  - Train: {len(train_ds)} normal images (augment={augment})")
    print(f"  - Test:  {len(test_ds)} total images ({num_normal_test} normal, {num_anomaly_test} anomalous)")
    print(f"  - Anomalies present: {sorted(list(set(defect_types) - {'good'}))}")
    print(f"  - Preprocessing: resize={resize_size}, crop={crop_size}, letterbox={letterbox}")

    masks: Optional[List[np.ndarray]] = None
    if compute_pixel_metrics:
        masks = [test_ds.get_mask(i) for i in range(len(test_ds))]

    results: Dict[str, Any] = {
        "category": category,
        "num_train": len(train_ds),
        "num_test": len(test_ds),
        "num_normal_test": num_normal_test,
        "num_anomaly_test": num_anomaly_test,
        "defect_types": sorted(list(set(defect_types) - {"good"})),
        "y_true": y_test_true.tolist(),
        "resize_size": resize_size,
        "crop_size": crop_size,
        "letterbox": letterbox,
        "augment": augment,
        "augment_profile": augment_profile,
        "augment_strength": augment_strength,
        "preprocess_steps": list(preprocess_steps),
        "deep_scales": list(deep_scales),
        "deep_layers": list(deep_layers),
        "models": {},
    }

    # -------------------------------------------------------------
    # 2. CLASSIC PIPELINE (CPU)
    # -------------------------------------------------------------
    print("\n--- [1/3] Classic Descriptors (LBP + GLCM + HOG + Gabor + HSV) ---")
    t0_classic_ext = time.time()

    train_classic_list = Parallel(n_jobs=n_jobs)(
        delayed(extract_classic_patch_descriptors)(
            train_ds[i]["classic_gray"],
            rgb_img=train_ds[i]["classic_rgb"],
            **classic_kwargs,
        )
        for i in range(len(train_ds))
    )
    train_classic_patches = np.vstack(train_classic_list)

    test_classic_list = Parallel(n_jobs=n_jobs)(
        delayed(extract_classic_patch_descriptors)(
            test_ds[i]["classic_gray"],
            rgb_img=test_ds[i]["classic_rgb"],
            **classic_kwargs,
        )
        for i in range(len(test_ds))
    )
    classic_ext_time = time.time() - t0_classic_ext
    print(f"  Extraction complete in {classic_ext_time:.2f}s.")
    print(f"  Classic train patches shape: {train_classic_patches.shape} (dim={train_classic_patches.shape[1]})")

    scaler = StandardScaler()
    train_classic_scaled = scaler.fit_transform(train_classic_patches)
    test_classic_scaled = [scaler.transform(p) for p in test_classic_list]

    classic_bank = MemoryBank(torch.from_numpy(train_classic_scaled), device=device)

    t0_classic_score = time.time()
    classic_scores = []
    classic_patch_scores: List[np.ndarray] = []
    for test_p in test_classic_scaled:
        score, patches = classic_bank.score_test_image(torch.from_numpy(test_p))
        classic_scores.append(score)
        classic_patch_scores.append(patches.numpy())
    classic_score_time = time.time() - t0_classic_score

    classic_auroc = roc_auc_score(y_test_true, classic_scores)
    classic_fpr, classic_tpr, _ = roc_curve(y_test_true, classic_scores)
    classic_mb_size = (train_classic_scaled.nbytes) / (1024 * 1024)

    print(f"  >> Classic Image AUROC: {classic_auroc:.4f} (Score time: {classic_score_time:.2f}s)")

    results["models"]["Classic (LBP+GLCM+HOG+Gabor+HSV)"] = _attach_evaluation_metrics(
        {
            "auroc": classic_auroc,
            "dim": train_classic_patches.shape[1],
            "memory_mb": classic_mb_size,
            "extract_time": classic_ext_time,
            "score_time": classic_score_time,
            "fpr": classic_fpr,
            "tpr": classic_tpr,
            "scores": classic_scores,
        },
        y_test_true.tolist(),
        classic_scores,
        defect_types,
        classic_patch_scores,
        masks,
        compute_pixel_metrics,
        (crop_size, crop_size),
        aupro_fpr_limit,
        aupro_thresholds,
    )

    # -------------------------------------------------------------
    # 3. DEEP FEATURES (GPU)
    # -------------------------------------------------------------
    print("\n--- [2/3] Deep Features (WideResNet-50-2, configurable layers/scales) ---")
    extractor = DeepFeatureExtractor(
        device=device,
        use_neighborhood_pooling=True,
        layers=deep_layers,
        scales=deep_scales,
    )
    feature_dim = extractor.output_dim
    print(f"  Deep feature dimension: {feature_dim} (layers={list(deep_layers)}, scales={list(deep_scales)})")

    train_loader = DataLoader(
        train_ds,
        batch_size=16,
        shuffle=False,
        num_workers=2,
        worker_init_fn=_worker_init_fn,
    )
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2)

    t0_deep_ext = time.time()
    train_deep_patches_list = []
    with torch.no_grad():
        for batch in train_loader:
            x = batch["deep_tensor"].to(device)
            patches = extractor(x)
            train_deep_patches_list.append(patches.reshape(-1, feature_dim).cpu())

    train_deep_patches = torch.cat(train_deep_patches_list, dim=0)

    test_deep_patches_list = []
    with torch.no_grad():
        for batch in test_loader:
            x = batch["deep_tensor"].to(device)
            patches = extractor(x)
            for i in range(patches.shape[0]):
                test_deep_patches_list.append(patches[i].cpu())

    deep_ext_time = time.time() - t0_deep_ext
    print(f"  Deep extraction complete in {deep_ext_time:.2f}s.")
    print(f"  Deep train patches shape: {train_deep_patches.shape} (dim={feature_dim})")

    deep_bank = MemoryBank(train_deep_patches, device=device)

    t0_deep_score = time.time()
    deep_scores = []
    deep_patch_scores: List[np.ndarray] = []
    for test_p in test_deep_patches_list:
        score, patches = deep_bank.score_test_image(test_p)
        deep_scores.append(score)
        deep_patch_scores.append(patches.numpy())
    deep_score_time = time.time() - t0_deep_score

    deep_auroc = roc_auc_score(y_test_true, deep_scores)
    deep_fpr, deep_tpr, _ = roc_curve(y_test_true, deep_scores)
    deep_mb_size = (train_deep_patches.element_size() * train_deep_patches.nelement()) / (1024 * 1024)

    print(f"  >> Deep Original ({feature_dim}D) Image AUROC: {deep_auroc:.4f} (Score time: {deep_score_time:.2f}s, Memory: {deep_mb_size:.1f} MB)")

    results["models"][f"WideResNet-50 ({feature_dim}D)"] = _attach_evaluation_metrics(
        {
            "auroc": deep_auroc,
            "dim": feature_dim,
            "memory_mb": deep_mb_size,
            "extract_time": deep_ext_time,
            "score_time": deep_score_time,
            "fpr": deep_fpr,
            "tpr": deep_tpr,
            "scores": deep_scores,
        },
        y_test_true.tolist(),
        deep_scores,
        defect_types,
        deep_patch_scores,
        masks,
        compute_pixel_metrics,
        (crop_size, crop_size),
        aupro_fpr_limit,
        aupro_thresholds,
    )

    # -------------------------------------------------------------
    # 4. DIMENSIONALITY REDUCTION (PCA on train normal patches)
    # -------------------------------------------------------------
    print("\n--- [3/3] Dimensionality Reduction (PCA on Normal Train Patches) ---")
    train_np = train_deep_patches.numpy()

    for d in pca_dims:
        pca_model, train_pca_np = fit_pca_reducer(
            train_np,
            n_components=d,
            max_fit_samples=50000,
            random_state=seed,
        )

        train_pca_tensor = torch.from_numpy(train_pca_np)
        pca_bank = MemoryBank(train_pca_tensor, device=device)

        test_pca_patches = [
            torch.from_numpy(pca_model.transform(p.numpy())) for p in test_deep_patches_list
        ]

        t0_pca_score = time.time()
        pca_scores = []
        pca_patch_scores: List[np.ndarray] = []
        for test_p in test_pca_patches:
            score, patches = pca_bank.score_test_image(test_p)
            pca_scores.append(score)
            pca_patch_scores.append(patches.numpy())
        pca_score_time = time.time() - t0_pca_score

        pca_auroc = roc_auc_score(y_test_true, pca_scores)
        pca_fpr, pca_tpr, _ = roc_curve(y_test_true, pca_scores)
        pca_mb_size = (train_pca_tensor.element_size() * train_pca_tensor.nelement()) / (1024 * 1024)
        compression_ratio = feature_dim / d

        model_name = f"WideResNet-50 + PCA ({d}D)"
        print(f"  >> {model_name}:")
        print(f"     AUROC: {pca_auroc:.4f} (Difference vs {feature_dim}D: {pca_auroc - deep_auroc:+.4f})")
        print(f"     Compression: {compression_ratio:.1f}x (Memory: {pca_mb_size:.1f} MB, Score time: {pca_score_time:.2f}s)")

        results["models"][model_name] = _attach_evaluation_metrics(
            {
                "auroc": pca_auroc,
                "dim": d,
                "memory_mb": pca_mb_size,
                "extract_time": deep_ext_time,
                "score_time": pca_score_time,
                "fpr": pca_fpr,
                "tpr": pca_tpr,
                "scores": pca_scores,
            },
            y_test_true.tolist(),
            pca_scores,
            defect_types,
            pca_patch_scores,
            masks,
            compute_pixel_metrics,
            (crop_size, crop_size),
            aupro_fpr_limit,
            aupro_thresholds,
        )

    return results
