"""Precompute analysis artifacts for the comparative notebook.

Outputs per category:
    - classic PCA 64D/32D metrics (image/pixel/AUPRO/F1, memory, time).
    - validation-normal score distributions for classic and deep branches,
      using an 80/20 split of the normal training set.
"""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.classic_features import extract_classic_patch_descriptors
from src.dataset import MVTecDataset
from src.deep_features import DeepFeatureExtractor
from src.experiment import configure_determinism, load_config, save_json, set_seed
from src.detectors import KNNBank
from src.metrics import (
    aupro,
    f1_at_best_threshold,
    image_auroc,
    pixel_auroc,
    upsample_score_map,
)


def _grid_from_len(num_patches: int) -> Tuple[int, int]:
    side = int(round(np.sqrt(num_patches)))
    if side * side != num_patches:
        raise ValueError(f"Patch score count {num_patches} is not a perfect square")
    return side, side


def _extract_classic(dataset: MVTecDataset, idx: int, kwargs: dict) -> np.ndarray:
    item = dataset[idx]
    return extract_classic_patch_descriptors(
        item["classic_gray"], rgb_img=item["classic_rgb"], **kwargs
    )


def _extract_deep(dataset: MVTecDataset, extractor: DeepFeatureExtractor, device, batch_size=16):
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    patches_list = []
    with torch.no_grad():
        for batch in loader:
            x = batch["deep_tensor"].to(device)
            patches = extractor(x)
            for i in range(patches.shape[0]):
                patches_list.append(patches[i].cpu())
    return patches_list


def _score_bank(bank: KNNBank, patch_list):
    scores, patch_scores = [], []
    for patches in patch_list:
        tensor = patches if torch.is_tensor(patches) else torch.from_numpy(np.asarray(patches, np.float32))
        score, values = bank.score(tensor)
        scores.append(score)
        patch_scores.append(values)
    return scores, patch_scores


def _metrics(scores, patch_scores, labels, masks, crop_size, aupro_thresholds):
    maps = [
        upsample_score_map(np.asarray(p, np.float32), _grid_from_len(len(p)), (crop_size, crop_size))
        for p in patch_scores
    ]
    return {
        "image_auroc": float(image_auroc(labels, scores)),
        "pixel_auroc": float(pixel_auroc(maps, masks)),
        "aupro": float(aupro(maps, masks, n_thresholds=aupro_thresholds)),
        "f1": float(f1_at_best_threshold(labels, scores)["f1"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute analysis artifacts.")
    parser.add_argument("--category", default="carpet")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--output-dir", default="./results/analysis")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aupro-thresholds", type=int, default=20)
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)
    configure_determinism()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    object_categories = {
        "bottle", "cable", "capsule", "hazelnut", "metal_nut",
        "pill", "screw", "toothbrush", "transistor", "zipper",
    }
    letterbox = bool(config.get("letterbox_objects", False)) and args.category in object_categories
    preprocess_steps = config.get("preprocess_steps", [])
    classic_kwargs = dict(config.get("classic", {}))
    crop_size = config.get("crop_size", 224)

    train_ds = MVTecDataset(
        config.get("dataset_root", "./MVTecAD"), args.category, split="train",
        resize_size=config.get("resize_size", 256), crop_size=crop_size,
        letterbox=letterbox, augment=config.get("augment", False),
        augment_profile=config.get("augment_profile", "standard"),
        augment_strength=config.get("augment_strength", 0.5),
        augmentation_policy=config.get("augmentation_policy", "global"),
        preprocess_steps=preprocess_steps, seed=args.seed,
    )
    test_ds = MVTecDataset(
        config.get("dataset_root", "./MVTecAD"), args.category, split="test",
        resize_size=config.get("resize_size", 256), crop_size=crop_size,
        letterbox=letterbox, augment=False, preprocess_steps=preprocess_steps, seed=args.seed,
    )

    n_jobs = config.get("n_jobs", 8)
    labels = [item["label"] for item in test_ds.samples]
    masks = [test_ds.get_mask(i) for i in range(len(test_ds))]

    print("Extracting classic features...")
    classic_train = Parallel(n_jobs=n_jobs)(
        delayed(_extract_classic)(train_ds, i, classic_kwargs) for i in range(len(train_ds))
    )
    classic_test = Parallel(n_jobs=n_jobs)(
        delayed(_extract_classic)(test_ds, i, classic_kwargs) for i in range(len(test_ds))
    )

    print("Extracting deep features...")
    extractor = DeepFeatureExtractor(
        device=device, use_neighborhood_pooling=True,
        layers=config.get("deep_layers", ["layer2", "layer3"]),
        scales=config.get("deep_scales", [1.0]),
    )
    deep_train = _extract_deep(train_ds, extractor, device)
    deep_test = _extract_deep(test_ds, extractor, device)

    classic_scaler = StandardScaler().fit(np.vstack(classic_train))
    classic_train_scaled_list = [classic_scaler.transform(p) for p in classic_train]
    classic_train_scaled = np.vstack(classic_train_scaled_list)
    classic_test_scaled = [classic_scaler.transform(p) for p in classic_test]

    # --- PCA explained variance ---
    max_components = min(
        classic_train_scaled.shape[1], classic_train_scaled.shape[0]
    )
    variance_model = PCA(n_components=max_components, random_state=args.seed)
    variance_model.fit(classic_train_scaled)
    classic_pca_variance = np.cumsum(
        variance_model.explained_variance_ratio_
    ).tolist()

    # --- Classic PCA (64D / 32D) ---
    classic_pca: Dict[str, Dict[str, float]] = {}
    for dim in [64, 32]:
        print(f"Classic PCA {dim}D...")
        t0 = time.time()
        pca = PCA(n_components=dim, random_state=args.seed)
        train_reduced = pca.fit_transform(classic_train_scaled)
        bank = KNNBank(torch.from_numpy(train_reduced), device=device)
        test_reduced = [pca.transform(p) for p in classic_test_scaled]
        scores, patch_scores = _score_bank(bank, test_reduced)
        values = _metrics(scores, patch_scores, labels, masks, crop_size, args.aupro_thresholds)
        values["memory_mb"] = bank.memory_bytes() / (1024 * 1024)
        values["time_s"] = time.time() - t0
        classic_pca[str(dim)] = values
        print(f"  {values}")

    # --- Validation split (80/20 normal training images) ---
    rng = np.random.RandomState(args.seed)
    permutation = rng.permutation(len(train_ds))
    split = int(0.8 * len(permutation))
    bank_indices = permutation[:split]
    val_indices = permutation[split:]

    validation_scores = {}

    classic_bank_features = np.vstack([classic_train_scaled_list[i] for i in bank_indices])
    classic_bank = KNNBank(torch.from_numpy(classic_bank_features), device=device)
    classic_val_scores, _ = _score_bank(
        classic_bank, [classic_train_scaled_list[i] for i in val_indices]
    )
    validation_scores["classic"] = [float(v) for v in classic_val_scores]

    deep_bank_features = torch.cat([deep_train[i] for i in bank_indices], dim=0)
    deep_val_patches = [deep_train[i] for i in val_indices]
    deep_bank = KNNBank(deep_bank_features, device=device)
    deep_val_scores, _ = _score_bank(deep_bank, deep_val_patches)
    validation_scores["deep"] = [float(v) for v in deep_val_scores]

    # Test scores from the same 80%-bank used for calibration, so thresholds
    # and bands are consistent across validation and test.
    classic_test_scores, _ = _score_bank(classic_bank, classic_test_scaled)
    deep_test_scores, _ = _score_bank(deep_bank, deep_test)
    test_scores = {
        "classic": [float(v) for v in classic_test_scores],
        "deep": [float(v) for v in deep_test_scores],
    }

    # Validation scores for the PCA-compressed deep banks (compression/triage interaction).
    deep_bank_np = deep_bank_features.numpy()
    deep_pca_variance = None
    for dim in [128, 64]:
        pca = PCA(n_components=dim, random_state=args.seed)
        if len(deep_bank_np) > 50000:
            fit_rng = np.random.RandomState(args.seed)
            fit_idx = fit_rng.choice(len(deep_bank_np), 50000, replace=False)
            pca.fit(deep_bank_np[fit_idx])
        else:
            pca.fit(deep_bank_np)
        if dim == 128:
            deep_pca_variance = np.cumsum(
                pca.explained_variance_ratio_
            ).tolist()
        pca_bank = KNNBank(torch.from_numpy(pca.transform(deep_bank_np)), device=device)
        val_reduced = [pca.transform(p.numpy()) for p in deep_val_patches]
        pca_val_scores, _ = _score_bank(pca_bank, val_reduced)
        validation_scores[f"deep_pca{dim}"] = [float(v) for v in pca_val_scores]

        test_reduced = [pca.transform(p.numpy()) for p in deep_test]
        pca_test_scores, _ = _score_bank(pca_bank, test_reduced)
        test_scores[f"deep_pca{dim}"] = [float(v) for v in pca_test_scores]

    payload = {
        "category": args.category,
        "classic_pca": classic_pca,
        "validation": validation_scores,
        "test_scores": test_scores,
        "pca_variance": {
            "classic": classic_pca_variance,
            "deep": deep_pca_variance,
        },
        "n_train": len(train_ds),
        "n_val": len(val_indices),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(payload, str(output_dir / f"{args.category}.json"))
    print(f"Saved: {output_dir / f'{args.category}.json'}")


if __name__ == "__main__":
    main()
