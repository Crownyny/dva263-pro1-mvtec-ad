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
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from src import registry
from src.dataset import MVTecDataset
from src.experiment import configure_determinism, load_config, save_json, set_seed
from src.metrics import f1_at_best_threshold, image_auroc
from src.pipeline import build_pipeline
from src.routers import NearestCentroidRouter
from src.splits import train_val_indices

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}


def _git_commit() -> str:
    """Short HEAD hash, suffixed with ``-dirty`` when tracked files have uncommitted changes."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"], check=False).returncode != 0
        return f"{commit}-dirty" if dirty else commit
    except Exception:
        return "unknown"


def _score_patches(pipeline, patches: np.ndarray) -> float:
    """Image score = max patch score, matching the rest of the pipeline."""
    reduced = pipeline.reducer.transform(np.asarray(patches, dtype=np.float32))
    _, patch_scores = pipeline.detector.score(
        torch.from_numpy(np.ascontiguousarray(reduced))
    )
    return float(np.max(patch_scores))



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
    parser.add_argument(
        "--calib-ratio", type=float, default=0.2,
        help="Fraction of normal train images held out to calibrate each category's score",
    )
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
    # Each detector is fitted on a bank subset only; the held-out normal split
    # calibrates that category's score so routed scores become comparable across
    # categories. Both subsets are defect-free train images: neither test
    # information nor defect labels enter the calibration.
    detectors = {}
    calibration: Dict[str, Tuple[float, float]] = {}
    calib_summary: Dict[str, Any] = {}
    for cat in cats:
        samples = images_by_category[cat]
        bank_idx, calib_idx = train_val_indices(len(samples), val_ratio=args.calib_ratio, seed=seed)
        det = build_pipeline(detector_cfg)
        det.fit([samples[i] for i in bank_idx], n_jobs=args.n_jobs)
        detectors[cat] = det

        calib_samples = [samples[i] for i in calib_idx]
        calib_patches = det.extractor.extract_many(calib_samples, n_jobs=args.n_jobs, stack=False)
        calib_scores = np.array([_score_patches(det, p) for p in calib_patches], dtype=np.float64)
        mu = float(calib_scores.mean())
        sigma = float(calib_scores.std())
        if not np.isfinite(sigma) or sigma <= 1e-12:
            sigma = 1.0  # degenerate calibration: fall back to a pure shift
        calibration[cat] = (mu, sigma)
        calib_summary[cat] = {
            "n_bank": int(len(bank_idx)), "n_calib": int(len(calib_idx)),
            "mu": mu, "sigma": sigma,
        }
    print(f"[two-stage] router+{len(detectors)} detectors ready | feature={args.feature} detector={args.detector}")

    # ---- Evaluate routing + routed anomaly detection on the test split ----
    y_true: List[int] = []
    scores_raw: List[float] = []
    scores_calibrated: List[float] = []
    routed_correct = 0
    total = 0
    per_cat_y: Dict[str, List[int]] = defaultdict(list)
    per_cat_s: Dict[str, List[float]] = defaultdict(list)
    routed_to: Dict[str, int] = defaultdict(int)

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
            routed_to[routed] += 1
            total += 1

            image_score = _score_patches(detectors[routed], arr)
            mu, sigma = calibration[routed]

            label = int(sample["label"])
            y_true.append(label)
            scores_raw.append(image_score)
            scores_calibrated.append((image_score - mu) / sigma)
            per_cat_y[cat].append(label)
            per_cat_s[cat].append(image_score)

    router_acc = routed_correct / max(1, total)
    overall_auroc_raw = float(image_auroc(y_true, scores_raw))
    overall_auroc_calibrated = float(image_auroc(y_true, scores_calibrated))
    per_cat_auroc = {}
    for cat in cats:
        try:
            per_cat_auroc[cat] = float(image_auroc(per_cat_y[cat], per_cat_s[cat]))
        except Exception:
            per_cat_auroc[cat] = float("nan")

    study = {
        "categories": cats, "feature": args.feature, "reducer": args.reducer,
        "detector": args.detector, "calib_ratio": args.calib_ratio, "seed": seed,
    }
    result = {
        "router_accuracy": router_acc,
        "routed_to": dict(routed_to),
        "overall_auroc": overall_auroc_calibrated,
        "overall_auroc_calibrated": overall_auroc_calibrated,
        "overall_auroc_raw": overall_auroc_raw,
        "f1": f1_at_best_threshold(y_true, scores_calibrated),
        "per_category_auroc": per_cat_auroc,
        "calibration": calib_summary,
        "num_test": total,
        "score_scale": "per-category z-score (normal validation holdout)",
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(json.dumps(study, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    payload = {
        "config_hash": config_hash, "commit": _git_commit(), "study": study,
        "categories": cats, "feature": args.feature, "detector": args.detector,
        "result": result,
    }
    out_path = out_dir / "two_stage.json"
    save_json(payload, str(out_path))
    print(
        f"[two-stage] router_acc={router_acc:.3f} "
        f"AUROC raw={overall_auroc_raw:.4f} calibrated={overall_auroc_calibrated:.4f} "
        f"| saved {out_path}"
    )


if __name__ == "__main__":
    main()
