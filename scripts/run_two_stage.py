"""Framing E extension (professor recommendation R6): two-stage pipeline.

Stage 1: a category router predicts the product category from the image.
Stage 2: the image is scored by that category's own anomaly detector.

This is an extension: standard MVTec assumes the category is known, so this
changes the protocol. The router uses only category labels (metadata), not
defect labels, so there is no one-class leakage.

Example (fast, CPU, classic features):
    python run_two_stage.py --categories carpet bottle metal_nut \
        --feature classic --reducer standardize --max-train-per-cat 40 --no-pixel
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from src import registry
from src.dataset import MVTecDataset
from src.experiment import configure_determinism, load_config, save_json, set_seed
from src.metrics import f1_at_best_threshold, image_auroc
from src.pipeline import build_pipeline
from src.routers import NearestCentroidRouter

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}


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


def _feature_kwargs(args, config: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    if args.feature == "classic":
        return dict(config.get("classic", {}))
    return {
        "device": device,
        "layers": tuple(config.get("deep_layers", ("layer2", "layer3"))),
        "scales": tuple(config.get("deep_scales", (1.0,))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-stage router -> detector (framing E / R6).")
    parser.add_argument("--categories", nargs="*", default=["carpet", "bottle", "metal_nut"])
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--feature", choices=["classic", "deep"], default="classic")
    parser.add_argument("--reducer", choices=["none", "standardize", "pca"], default="standardize")
    parser.add_argument("--detector", choices=["knn", "coreset"], default="knn")
    parser.add_argument("--max-train-per-cat", type=int, default=0, help="0 = all")
    parser.add_argument("--output-dir", default="./results/two_stage")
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
    cats = list(args.categories)

    feature_kwargs = _feature_kwargs(args, config, device)
    detector_cfg = {
        "feature": args.feature,
        "feature_kwargs": feature_kwargs,
        "reducer": args.reducer,
        "detector": args.detector,
    }

    # ---- Stage 1: router (fitted on normal train images of each category) ----
    router_extractor = registry.get(registry.EXTRACTORS, args.feature)(**feature_kwargs)
    router = NearestCentroidRouter(router_extractor, n_jobs=args.n_jobs)
    images_by_category: Dict[str, List[Any]] = {}
    for cat in cats:
        ds = MVTecDataset(root, cat, split="train", **_ds_kwargs(config, cat, bool(config.get("augment", True)), seed))
        n = len(ds) if args.max_train_per_cat <= 0 else min(args.max_train_per_cat, len(ds))
        images_by_category[cat] = [ds[i] for i in range(n)]
    router.fit(images_by_category)

    # ---- Stage 2: one detector per category (reuses the Pipeline) ----
    detectors = {}
    for cat in cats:
        det = build_pipeline(detector_cfg)
        det.fit(images_by_category[cat], n_jobs=args.n_jobs)
        detectors[cat] = det
    print(f"[two-stage] router+{len(detectors)} detectors ready | feature={args.feature} detector={args.detector}")

    # ---- Evaluate routing + routed anomaly detection on the test split ----
    y_true: List[int] = []
    scores: List[float] = []
    routed_correct = 0
    total = 0
    per_cat_y: Dict[str, List[int]] = defaultdict(list)
    per_cat_s: Dict[str, List[float]] = defaultdict(list)

    for cat in cats:
        test_ds = MVTecDataset(root, cat, split="test", **_ds_kwargs(config, cat, False, seed))
        test_samples = [test_ds[i] for i in range(len(test_ds))]
        if hasattr(router_extractor, "extract_many"):
            patch_list = router_extractor.extract_many(test_samples, n_jobs=args.n_jobs, stack=False)
        else:
            patch_list = [router_extractor.extract_one(s) for s in test_samples]
        for sample, patches in zip(test_samples, patch_list):
            arr = np.asarray(patches, dtype=np.float32)
            pooled = arr if arr.ndim == 1 else arr.mean(axis=0)
            routed = router.predict_pooled(pooled)
            routed_correct += int(routed == cat)
            total += 1
            det = detectors[routed]
            reduced = det.reducer.transform(arr)
            _, patch_scores = det.detector.score(torch.from_numpy(np.ascontiguousarray(reduced)))
            image_score = float(np.max(patch_scores))
            label = int(sample["label"])
            y_true.append(label)
            scores.append(image_score)
            per_cat_y[cat].append(label)
            per_cat_s[cat].append(image_score)

    router_acc = routed_correct / max(1, total)
    overall_auroc = float(image_auroc(y_true, scores))
    per_cat_auroc = {}
    for cat in cats:
        try:
            per_cat_auroc[cat] = float(image_auroc(per_cat_y[cat], per_cat_s[cat]))
        except Exception:
            per_cat_auroc[cat] = float("nan")

    result = {
        "router_accuracy": router_acc,
        "overall_auroc": overall_auroc,
        "f1": f1_at_best_threshold(y_true, scores),
        "per_category_auroc": per_cat_auroc,
        "num_test": total,
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"categories": cats, "feature": args.feature, "detector": args.detector, "result": result}
    out_path = out_dir / "two_stage.json"
    save_json(payload, str(out_path))
    print(f"[two-stage] router_acc={router_acc:.3f} overall_AUROC={overall_auroc:.4f} | saved {out_path}")


if __name__ == "__main__":
    main()
