"""Deep-feature ablations (Feature Construction rubric): layers, scales, pooling.

Runs the same detector (1-NN memory bank) on frozen WideResNet-50-2 features with
different layer combinations, input scales and neighbourhood pooling, on a small
set of categories. This isolates the contribution of the feature design choices.

Example:
    python -m scripts.run_feature_ablation --categories carpet bottle --output-dir results/feature_ablation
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
from src.metrics import aupro, image_auroc, pixel_auroc, upsample_score_map
from src.pipeline import build_pipeline
from src.thresholds import balanced_accuracy_at_threshold, f1_at_threshold, percentile_threshold

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}

VARIANTS = {
    "baseline_l2_l3": {"layers": ("layer2", "layer3"), "scales": (1.0,), "pooling": True},
    "layer2_only": {"layers": ("layer2",), "scales": (1.0,), "pooling": True},
    "layer3_only": {"layers": ("layer3",), "scales": (1.0,), "pooling": True},
    "multiscale_1.0_1.5": {"layers": ("layer2", "layer3"), "scales": (1.0, 1.5), "pooling": True},
    "no_pooling": {"layers": ("layer2", "layer3"), "scales": (1.0,), "pooling": False},
}


def _grid(num_patches: int):
    side = int(round(np.sqrt(num_patches)))
    if side * side != num_patches:
        raise ValueError("patch scores are not a square grid")
    return side, side


def _ds(config, category, split, seed):
    return MVTecDataset(
        config.get("dataset_root", "./MVTecAD"), category, split=split, augment=(split == "train"),
        resize_size=int(config.get("resize_size", 256)),
        crop_size=int(config.get("crop_size", 224)),
        letterbox=bool(config.get("letterbox_objects", True)) and category in OBJECT_CATEGORIES,
        augment_profile=str(config.get("augment_profile", "standard")),
        augment_strength=float(config.get("augment_strength", 0.5)),
        augmentation_policy=str(config.get("augmentation_policy", "per_type")),
        preprocess_steps=tuple(config.get("preprocess_steps", ())),
        seed=seed,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Deep feature ablations.")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--categories", nargs="*", default=["carpet", "bottle"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pixel", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--output-dir", default="./results/feature_ablation")
    p.add_argument("--resume", action="store_true", default=True)
    args = p.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)
    configure_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crop = int(config.get("crop_size", 224))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Dict[str, Any]] = {}
    existing = out_dir / "feature_ablation.json"
    if existing.exists() and args.resume:
        try:
            summary = json.loads(existing.read_text()).get("results", {})
            print(f"[ablation] resuming from {existing}: {sorted(summary)}", flush=True)
        except json.JSONDecodeError:
            summary = {}
    for variant, spec in VARIANTS.items():
        if variant in summary:
            print(f"[ablation] skip {variant} (already done)", flush=True)
            continue
        rows = {}
        for cat in args.categories:
            train_ds = _ds(config, cat, "train", args.seed)
            test_ds = _ds(config, cat, "test", args.seed)
            pipe = build_pipeline({
                "feature": "deep",
                "feature_kwargs": {
                    "device": device,
                    "layers": spec["layers"],
                    "scales": spec["scales"],
                    "use_neighborhood_pooling": spec["pooling"],
                },
                "reducer": "none",
                "detector": "knn",
            })
            pipe.fit([train_ds[i] for i in range(len(train_ds))], n_jobs=args.n_jobs)
            test_samples = [test_ds[i] for i in range(len(test_ds))]
            scored = pipe.score_many(test_samples, n_jobs=args.n_jobs)
            y = [int(s["label"]) for s in test_samples]
            scores = [float(sc) for sc, _ in scored]
            entry = {"auroc": float(image_auroc(y, scores)),
                     "memory_mb": pipe.memory_bytes() / (1024 * 1024),
                     "dim": int(pipe.detector.features.shape[1]) if hasattr(pipe.detector, "features") else None}
            if not args.no_pixel:
                masks = [test_ds.get_mask(i) for i in range(len(test_ds))]
                maps = [upsample_score_map(np.asarray(ps, np.float32), _grid(len(ps)), (crop, crop))
                        for _, ps in scored]
                entry["pixel_auroc"] = float(pixel_auroc(maps, masks))
                entry["aupro"] = float(aupro(maps, masks, fpr_limit=0.3, n_thresholds=50))
            rows[cat] = entry
            print(f"[ablation] {variant} {cat}: AUROC={entry['auroc']:.4f} dim={entry['dim']} mem={entry['memory_mb']:.1f}MB")
        summary[variant] = rows
        save_json({"variants": {k: {"layers": list(v["layers"]), "scales": list(v["scales"]), "pooling": v["pooling"]} for k, v in VARIANTS.items()},
                   "results": summary}, str(out_dir / "feature_ablation.json"))

    print(f"[ablation] wrote {out_dir / 'feature_ablation.json'}")


if __name__ == "__main__":
    main()
