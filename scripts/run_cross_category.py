"""Framing D extension: leave-one-category-out (cross-category generalization).

Trains one detector on pooled normal images of the *training* categories and
evaluates on a held-out category it never saw. This is an extension, not the
main benchmark (standard MVTec assumes the category is known).

Example (fast, CPU, classic features):
    python run_cross_category.py --held-out bottle --feature classic \
        --reducer standardize --detector knn --max-train-per-cat 40 --no-pixel
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from src.dataset import MVTecDataset
from src.experiment import configure_determinism, load_config, save_json, set_seed
from src.metrics import (
    aupro,
    f1_at_best_threshold,
    image_auroc,
    pixel_auroc,
    upsample_score_map,
)
from src.pipeline import build_pipeline

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}


def _grid_from_len(num_patches: int):
    side = int(round(np.sqrt(num_patches)))
    if side * side != num_patches:
        raise ValueError(f"Patch score count {num_patches} is not a perfect square")
    return side, side


def _ds_kwargs(config: Dict[str, Any], category: str, augment: bool, seed: int) -> Dict[str, Any]:
    return dict(
        resize_size=int(config.get("resize_size", 256)),
        crop_size=int(config.get("crop_size", 224)),
        letterbox=bool(config.get("letterbox_objects", True)) and category in OBJECT_CATEGORIES,
        augment=augment,
        augment_profile=str(config.get("augment_profile", "standard")),
        augment_strength=float(config.get("augment_strength", 0.5)),
        augmentation_policy=str(config.get("augmentation_policy", "global")),
        preprocess_steps=tuple(config.get("preprocess_steps", ())),
        seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Leave-one-category-out (framing D).")
    parser.add_argument("--held-out", required=True)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--train-categories", nargs="*", default=None)
    parser.add_argument("--feature", choices=["classic", "deep"], default="classic")
    parser.add_argument("--reducer", choices=["none", "standardize", "pca"], default="standardize")
    parser.add_argument("--reducer-kwargs", default="{}")
    parser.add_argument("--detector", choices=["knn", "coreset", "mahalanobis"], default="knn")
    parser.add_argument("--detector-kwargs", default="{}")
    parser.add_argument("--max-train-per-cat", type=int, default=0, help="0 = all training images")
    parser.add_argument("--output-dir", default="./results/cross_category")
    parser.add_argument("--no-pixel", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    set_seed(seed)
    configure_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = config.get("dataset_root", "./MVTecAD")

    all_cats = list(config.get("categories", []))
    train_cats = args.train_categories or [c for c in all_cats if c != args.held_out]
    train_cats = [c for c in train_cats if c != args.held_out]

    samples: List[Dict[str, Any]] = []
    for cat in train_cats:
        ds = MVTecDataset(root, cat, split="train", **_ds_kwargs(config, cat, bool(config.get("augment", True)), seed))
        n = len(ds) if args.max_train_per_cat <= 0 else min(args.max_train_per_cat, len(ds))
        samples.extend(ds[i] for i in range(n))

    feature_kwargs = dict(config.get("classic", {})) if args.feature == "classic" else {
        "device": device,
        "layers": tuple(config.get("deep_layers", ("layer2", "layer3"))),
        "scales": tuple(config.get("deep_scales", (1.0,))),
    }
    pipe = build_pipeline({
        "feature": args.feature,
        "feature_kwargs": feature_kwargs,
        "reducer": args.reducer,
        "reducer_kwargs": json.loads(args.reducer_kwargs),
        "detector": args.detector,
        "detector_kwargs": json.loads(args.detector_kwargs),
    })
    print(f"[cross-category] held-out={args.held_out} train_cats={len(train_cats)} samples={len(samples)}")
    pipe.fit(samples, n_jobs=args.n_jobs)

    test_ds = MVTecDataset(root, args.held_out, split="test", **_ds_kwargs(config, args.held_out, False, seed))
    test_samples = [test_ds[i] for i in range(len(test_ds))]
    scored = pipe.score_many(test_samples, n_jobs=args.n_jobs)
    y_true = [int(s["label"]) for s in test_samples]
    scores = [float(sc) for sc, _ in scored]
    patch_scores = [np.asarray(p, dtype=np.float32) for _, p in scored]

    crop = int(config.get("crop_size", 224))
    result: Dict[str, Any] = {
        "auroc": float(image_auroc(y_true, scores)),
        "f1": f1_at_best_threshold(y_true, scores),
        "num_test": len(test_ds),
    }
    if not args.no_pixel:
        masks = [test_ds.get_mask(i) for i in range(len(test_ds))]
        score_maps = [upsample_score_map(p, _grid_from_len(len(p)), (crop, crop)) for p in patch_scores]
        result["pixel_auroc"] = float(pixel_auroc(score_maps, masks))
        result["aupro"] = float(aupro(score_maps, masks, fpr_limit=0.3, n_thresholds=50))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"held_out": args.held_out, "train_categories": train_cats, "pipeline": pipe.name, "result": result}
    out_path = out_dir / f"cross_category_{args.held_out}.json"
    save_json(payload, str(out_path))
    print(f"[cross-category] AUROC={result['auroc']:.4f} | saved {out_path}")


if __name__ == "__main__":
    main()
