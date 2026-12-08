"""Phase 3: fair comparison of detector families on shared features."""
import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel, delayed
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

from src.classic_features import extract_classic_patch_descriptors
from src.dataset import MVTecDataset
from src.deep_features import DeepFeatureExtractor
from src.detectors import (
    GlobalAnomalyDetector,
    KNNBank,
    MahalanobisDetector,
    StaticTemplateDetector,
    global_features,
    greedy_k_center,
)
from src.experiment import configure_determinism, load_config, save_json, set_seed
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


def _align_classic_patches(patches: np.ndarray, out_hw=(28, 28)) -> np.ndarray:
    array = np.asarray(patches, dtype=np.float32)
    side = int(round(np.sqrt(array.shape[0])))
    tensor = torch.from_numpy(array).reshape(side, side, -1).permute(2, 0, 1).unsqueeze(0)
    tensor = F.interpolate(tensor, size=out_hw, mode="bilinear", align_corners=False)
    return tensor.squeeze(0).permute(1, 2, 0).reshape(out_hw[0] * out_hw[1], -1).numpy()


def _extract_classic(dataset: MVTecDataset, idx: int, kwargs: dict) -> np.ndarray:
    item = dataset[idx]
    return extract_classic_patch_descriptors(
        item["classic_gray"], rgb_img=item["classic_rgb"], **kwargs
    )


def _extract_deep(dataset: MVTecDataset, extractor: DeepFeatureExtractor, device, batch_size=16):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    patches_list = []
    with torch.no_grad():
        for batch in loader:
            x = batch["deep_tensor"].to(device)
            patches = extractor(x)
            for i in range(patches.shape[0]):
                patches_list.append(patches[i].cpu())
    return patches_list


def _score_bank(bank, patch_list):
    scores, patch_scores = [], []
    for patches in patch_list:
        tensor = patches if torch.is_tensor(patches) else torch.from_numpy(np.asarray(patches, np.float32))
        score, values = bank.score(tensor)
        scores.append(score)
        patch_scores.append(values)
    return scores, patch_scores


def _metrics(scores, patch_scores, labels, masks, crop_size, aupro_thresholds):
    result = {
        "image_auroc": float(image_auroc(labels, scores)),
        "f1": float(f1_at_best_threshold(labels, scores)["f1"]),
    }
    if patch_scores is not None:
        maps = []
        for patches in patch_scores:
            array = np.asarray(patches, dtype=np.float32)
            if array.ndim == 1:
                maps.append(upsample_score_map(array, _grid_from_len(len(array)), (crop_size, crop_size)))
            else:
                maps.append(array)
        result["pixel_auroc"] = float(pixel_auroc(maps, masks))
        result["aupro"] = float(aupro(maps, masks, n_thresholds=aupro_thresholds))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 detector-family comparison.")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--output-dir", default="./results/phase3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--coreset-size", type=int, default=2000)
    parser.add_argument("--coreset-candidates", type=int, default=10000)
    parser.add_argument("--fusion-max-images", type=int, default=40)
    parser.add_argument("--fusion-coreset-size", type=int, default=1000)
    parser.add_argument("--fusion-coreset-candidates", type=int, default=5000)
    parser.add_argument("--aupro-thresholds", type=int, default=20)
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)
    configure_determinism()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    letterbox = bool(config.get("letterbox_objects", False)) and args.category in {
        "bottle", "cable", "capsule", "hazelnut", "metal_nut",
        "pill", "screw", "toothbrush", "transistor", "zipper",
    }
    preprocess_steps = config.get("preprocess_steps", [])
    classic_kwargs = dict(config.get("classic", {}))

    train_ds = MVTecDataset(
        config.get("dataset_root", "./MVTecAD"), args.category, split="train",
        resize_size=config.get("resize_size", 256), crop_size=config.get("crop_size", 224),
        letterbox=letterbox, augment=config.get("augment", False),
        augment_profile=config.get("augment_profile", "standard"),
        augment_strength=config.get("augment_strength", 0.5),
        augmentation_policy=config.get("augmentation_policy", "global"),
        preprocess_steps=preprocess_steps, seed=args.seed,
    )
    test_ds = MVTecDataset(
        config.get("dataset_root", "./MVTecAD"), args.category, split="test",
        resize_size=config.get("resize_size", 256), crop_size=config.get("crop_size", 224),
        letterbox=letterbox, augment=False,
        preprocess_steps=preprocess_steps, seed=args.seed,
    )
    crop_size = config.get("crop_size", 224)
    labels = [item["label"] for item in test_ds.samples]
    masks = [test_ds.get_mask(i) for i in range(len(test_ds))]

    n_jobs = config.get("n_jobs", 8)
    print("Extracting classical features...")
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
    # Built lazily: feature_fusion does not need the full concatenated tensor.
    deep_train_tensor = None

    classic_scaler = StandardScaler().fit(np.vstack(classic_train))
    classic_train_scaled = [classic_scaler.transform(p) for p in classic_train]
    classic_test_scaled = [classic_scaler.transform(p) for p in classic_test]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / f"{args.category}_methods.json"

    results: Dict[str, Dict[str, float]] = {}
    if args.resume and output_json.exists():
        with open(output_json, "r", encoding="utf-8") as handle:
            results = json.load(handle).get("methods", {})
        print(f"Resuming with {len(results)} methods")

    methods = args.methods or [
        "classic_knn", "deep_knn", "deep_coreset",
        "classic_mahalanobis", "deep_mahalanobis",
        "deep_ocsvm", "deep_iforest", "static_template",
        "rank_fusion", "feature_fusion",
    ]

    classic_scores = None
    deep_scores = None

    for method in methods:
        if method in results:
            print(f"Skipping {method} (already saved)")
            continue
        print(f"\n--- {method} ---")
        t0 = time.time()

        if method == "classic_knn":
            bank = KNNBank(torch.from_numpy(np.vstack(classic_train_scaled)), device=device)
            scores, patch_scores = _score_bank(bank, classic_test_scaled)
            memory = bank.memory_bytes()
            classic_scores = scores

        elif method == "deep_knn":
            if deep_train_tensor is None:
                deep_train_tensor = torch.cat(deep_train, dim=0)
            bank = KNNBank(deep_train_tensor, device=device)
            scores, patch_scores = _score_bank(bank, deep_test)
            memory = bank.memory_bytes()
            deep_scores = scores

        elif method == "deep_coreset":
            if deep_train_tensor is None:
                deep_train_tensor = torch.cat(deep_train, dim=0)
            coreset = greedy_k_center(
                deep_train_tensor, args.coreset_size, args.coreset_candidates,
                args.seed, device,
            )
            bank = KNNBank(coreset, device=device)
            scores, patch_scores = _score_bank(bank, deep_test)
            memory = bank.memory_bytes()

        elif method == "classic_mahalanobis":
            detector = MahalanobisDetector(
                torch.from_numpy(np.vstack(classic_train_scaled)), device=device
            )
            scores, patch_scores = _score_bank(detector, classic_test_scaled)
            memory = detector.memory_bytes()

        elif method == "deep_mahalanobis":
            if deep_train_tensor is None:
                deep_train_tensor = torch.cat(deep_train, dim=0)
            detector = MahalanobisDetector(deep_train_tensor, device=device)
            scores, patch_scores = _score_bank(detector, deep_test)
            memory = detector.memory_bytes()

        elif method in ("deep_ocsvm", "deep_iforest"):
            train_global = global_features(deep_train)
            test_global = global_features(deep_test)
            detector = GlobalAnomalyDetector(
                train_global,
                method="ocsvm" if method == "deep_ocsvm" else "iforest",
                seed=args.seed,
            )
            scores = detector.score(test_global).tolist()
            patch_scores = None
            memory = 0

        elif method == "static_template":
            train_images = [train_ds[i]["classic_gray"] for i in range(len(train_ds))]
            detector = StaticTemplateDetector(train_images)
            scores, patch_scores = [], []
            for i in range(len(test_ds)):
                score, z_map = detector.score(test_ds[i]["classic_gray"])
                scores.append(score)
                patch_scores.append(z_map)
            memory = detector.memory_bytes()

        elif method == "rank_fusion":
            from scipy.stats import rankdata

            if classic_scores is None or deep_scores is None:
                raise RuntimeError("rank_fusion requires classic_knn and deep_knn first")
            ra = rankdata(classic_scores) / len(classic_scores)
            rb = rankdata(deep_scores) / len(deep_scores)
            scores = ((ra + rb) / 2.0).tolist()
            patch_scores = None
            memory = 0

        elif method == "feature_fusion":
            # Memory-safe: use a subset of training images and score test
            # images one by one instead of materializing the full fused set.
            num_fusion = min(len(classic_train), args.fusion_max_images)
            rng = np.random.RandomState(args.seed)
            subset = rng.choice(len(classic_train), num_fusion, replace=False)
            classic_subset = [classic_train[i] for i in subset]
            deep_subset = [deep_train[i] for i in subset]

            classic_ff_scaler = StandardScaler().fit(
                np.vstack([_align_classic_patches(p) for p in classic_subset])
            )
            deep_ff_scaler = StandardScaler().fit(
                np.vstack([p.numpy() for p in deep_subset])
            )
            fused_train = np.vstack([
                np.concatenate([
                    classic_ff_scaler.transform(_align_classic_patches(cp)),
                    deep_ff_scaler.transform(dp.numpy()),
                ], axis=1)
                for cp, dp in zip(classic_subset, deep_subset)
            ])
            coreset = greedy_k_center(
                torch.from_numpy(fused_train),
                args.fusion_coreset_size,
                args.fusion_coreset_candidates,
                args.seed,
                device,
            )
            del fused_train
            gc.collect()

            bank = KNNBank(coreset, device=device)
            scores, patch_scores = [], []
            for cp, dp in zip(classic_test, deep_test):
                fused = np.concatenate([
                    classic_ff_scaler.transform(_align_classic_patches(cp)),
                    deep_ff_scaler.transform(dp.numpy()),
                ], axis=1)
                score, values = bank.score(torch.from_numpy(fused))
                scores.append(score)
                patch_scores.append(values)
            memory = bank.memory_bytes()

        else:
            raise ValueError(f"Unknown method: {method}")

        elapsed = time.time() - t0
        values = _metrics(scores, patch_scores, labels, masks, crop_size, args.aupro_thresholds)
        values["memory_mb"] = memory / (1024 * 1024)
        values["time_s"] = elapsed
        results[method] = values
        print(
            f"  image={values['image_auroc']:.4f} "
            f"pixel={values.get('pixel_auroc', float('nan')):.4f} "
            f"aupro={values.get('aupro', float('nan')):.4f} "
            f"f1={values['f1']:.4f} mem={values['memory_mb']:.1f}MB time={elapsed:.1f}s"
        )

        save_json(
            {"category": args.category, "methods": results},
            str(output_json),
        )
        if "bank" in locals():
            del bank
        if "detector" in locals():
            del detector
        torch.cuda.empty_cache()

    save_json({"category": args.category, "methods": results}, str(output_json))

    # Plot image AUROC and AUPRO per method.
    names = [name for name in methods if name in results]
    image_values = [results[n]["image_auroc"] for n in names]
    aupro_values = [results[n].get("aupro", np.nan) for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=150)
    axes[0].barh(names, image_values, color="#1D3557")
    axes[0].set_xlim(0.4, 1.02)
    axes[0].set_title("Image AUROC")
    axes[0].grid(True, axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(names, aupro_values, color="#E63946")
    axes[1].set_xlim(0.0, 1.02)
    axes[1].set_title("AUPRO (where applicable)")
    axes[1].grid(True, axis="x", linestyle="--", alpha=0.4)

    fig.suptitle(f"Phase 3 detector comparison — {args.category}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / f"{args.category}_methods.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {output_json}")


if __name__ == "__main__":
    main()
