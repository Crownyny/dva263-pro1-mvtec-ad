"""Run a single-category experiment through the composable Pipeline (seams).

This is the *additive* runner for the ports/adapters: it does NOT modify
``evaluate_category`` or the existing runners. It lets us run any
(feature, reducer, detector) configuration, including the add-on detectors.

Examples
--------
    # Deep features + kNN (should reproduce the deep baseline)
    python run_pipeline.py --category carpet --feature deep --detector knn --no-pixel

    # Classic descriptors + standardisation + kNN
    python run_pipeline.py --category carpet --feature classic --reducer standardize \
        --detector knn --no-pixel

    # Deep + PCA 128 + coreset
    python run_pipeline.py --category bottle --feature deep --reducer pca \
        --reducer-kwargs '{"n_components": 128}' --detector coreset \
        --detector-kwargs '{"coreset_size": 2000}' --no-pixel
"""
from __future__ import annotations

import argparse
import json
import time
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
    per_defect_type_auroc,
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


def _jsonable(obj: Any) -> Any:
    """Make a config dict JSON-safe (e.g. torch.device -> str)."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, torch.device):
        return str(obj)
    return obj


def _feature_config(args, config: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    if args.feature == "classic":
        c = dict(config.get("classic", {}))
        return {"feature": "classic", "feature_kwargs": c}
    return {
        "feature": "deep",
        "feature_kwargs": {
            "device": device,
            "layers": tuple(config.get("deep_layers", ("layer2", "layer3"))),
            "scales": tuple(config.get("deep_scales", (1.0,))),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one category through the composable Pipeline.")
    parser.add_argument("--category", required=True)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--feature", choices=["classic", "deep"], default="deep")
    parser.add_argument("--reducer", choices=["none", "standardize", "pca"], default="none")
    parser.add_argument("--reducer-kwargs", default="{}", help="JSON kwargs for the reducer")
    parser.add_argument("--detector", choices=["knn", "coreset", "mahalanobis"], default="knn")
    parser.add_argument("--detector-kwargs", default="{}", help="JSON kwargs for the detector")
    parser.add_argument("--output-dir", default="./results/pipeline")
    parser.add_argument("--no-pixel", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=8, help="parallel workers for classic extraction")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else int(config.get("seed", 42))
    set_seed(seed)
    configure_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    letterbox = bool(config.get("letterbox_objects", True)) and args.category in OBJECT_CATEGORIES
    ds_kwargs = dict(
        resize_size=int(config.get("resize_size", 256)),
        crop_size=int(config.get("crop_size", 224)),
        letterbox=letterbox,
        augment_profile=str(config.get("augment_profile", "standard")),
        augment_strength=float(config.get("augment_strength", 0.5)),
        augmentation_policy=str(config.get("augmentation_policy", "global")),
        preprocess_steps=tuple(config.get("preprocess_steps", ())),
        seed=seed,
    )
    root = config.get("dataset_root", "./MVTecAD")
    train_ds = MVTecDataset(root, args.category, split="train", augment=bool(config.get("augment", True)), **ds_kwargs)
    test_ds = MVTecDataset(root, args.category, split="test", augment=False, **ds_kwargs)

    pipe_cfg: Dict[str, Any] = _feature_config(args, config, device)
    pipe_cfg["reducer"] = args.reducer
    pipe_cfg["reducer_kwargs"] = json.loads(args.reducer_kwargs)
    pipe_cfg["detector"] = args.detector
    pipe_cfg["detector_kwargs"] = json.loads(args.detector_kwargs)
    pipe = build_pipeline(pipe_cfg)

    print(f"[run_pipeline] {args.category}: {pipe.name} | train={len(train_ds)} test={len(test_ds)} device={device}")

    t0 = time.time()
    pipe.fit([train_ds[i] for i in range(len(train_ds))], n_jobs=args.n_jobs)
    fit_time = time.time() - t0

    test_samples = [test_ds[i] for i in range(len(test_ds))]
    t0 = time.time()
    scored = pipe.score_many(test_samples, n_jobs=args.n_jobs)
    score_time = time.time() - t0
    y_true = [int(s["label"]) for s in test_samples]
    defect_types = [str(s["defect_type"]) for s in test_samples]
    scores = [float(sc) for sc, _ in scored]
    patch_scores = [np.asarray(p, dtype=np.float32) for _, p in scored]

    crop = int(config.get("crop_size", 224))
    entry: Dict[str, Any] = {
        "auroc": float(image_auroc(y_true, scores)),
        "f1": f1_at_best_threshold(y_true, scores),
        "per_defect_auroc": per_defect_type_auroc(y_true, scores, defect_types),
        "memory_mb": pipe.memory_bytes() / (1024 * 1024),
        "fit_time": fit_time,
        "score_time": score_time,
        "dim": int(patch_scores[0].shape[0]) if patch_scores else 0,
        "scores": scores,
        "y_true": y_true,
    }
    if not args.no_pixel:
        masks = [test_ds.get_mask(i) for i in range(len(test_ds))]
        score_maps = [
            upsample_score_map(p, _grid_from_len(len(p)), (crop, crop)) for p in patch_scores
        ]
        entry["pixel_auroc"] = float(pixel_auroc(score_maps, masks))
        entry["aupro"] = float(aupro(score_maps, masks, fpr_limit=0.3, n_thresholds=50))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"category": args.category, "pipeline": pipe.name, "config": _jsonable(pipe_cfg), "result": entry}
    out_path = out_dir / f"{args.category}_{args.feature}_{args.reducer}_{args.detector}.json"
    save_json(payload, str(out_path))

    print(
        f"[run_pipeline] AUROC={entry['auroc']:.4f} F1={entry['f1']['f1'] if isinstance(entry['f1'], dict) else entry['f1']:.4f} "
        f"mem={entry['memory_mb']:.1f}MB fit={fit_time:.1f}s score={score_time:.1f}s"
    )
    print(f"[run_pipeline] saved: {out_path}")


if __name__ == "__main__":
    main()
