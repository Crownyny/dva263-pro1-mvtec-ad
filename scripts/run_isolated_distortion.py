"""R3: isolated-distortion training and testing.

For each corruption type, the memory bank is trained on normal images corrupted
with **that one distortion only**, the threshold is set on a held-out normal
split under the same distortion, and the fixed test set is corrupted with the
same distortion (mask-aligned for geometric corruptions). This complements the
mixed-profile study and answers the professor's isolated-noise recommendation.

Example:
    python -m scripts.run_isolated_distortion --categories carpet bottle \
        --corruptions gaussian_blur gaussian_noise perspective rotation \
        --severity 0.6 --output-dir results/evaluation/isolated
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from src.corruption import apply_corruption_pair
from src.dataset import MVTecDataset
from src.enhancement import apply_preprocess_steps
from src.experiment import configure_determinism, load_config, save_json, set_seed
from src.metrics import aupro, image_auroc, pixel_auroc, upsample_score_map
from src.pipeline import build_pipeline
from src.splits import train_val_indices
from src.thresholds import balanced_accuracy_at_threshold, f1_at_threshold, percentile_threshold

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}
DEV_CATEGORIES = ["carpet", "leather", "bottle", "metal_nut"]


def _sid(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _grid(num_patches: int):
    side = int(round(np.sqrt(num_patches)))
    if side * side != num_patches:
        raise ValueError("patch scores are not a square grid")
    return side, side


def _fpr(y_true, scores, threshold) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    normals = y == 0
    return float((s[normals] >= threshold).mean()) if normals.any() else float("nan")


def _corrupt_sample(ds: MVTecDataset, sample: Dict[str, Any], idx: int,
                    name: str, severity: float, seed: int):
    img = ds.base_transform(Image.open(sample["path"]).convert("RGB"))
    rng = np.random.RandomState(seed * 100000 + idx)
    img, mask = apply_corruption_pair(img, ds.get_mask(idx), name, severity, rng)
    if ds.preprocess_steps:
        img = apply_preprocess_steps(img, ds.preprocess_steps)
    out = dict(sample)
    out["classic_rgb"] = np.asarray(img, dtype=np.uint8)
    out["classic_gray"] = np.asarray(img.convert("L"), dtype=np.uint8)
    out["deep_tensor"] = ds.deep_transform(img)
    return out, mask


def main() -> None:
    p = argparse.ArgumentParser(description="Isolated-distortion train/test study (R3).")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--categories", nargs="*", default=DEV_CATEGORIES)
    p.add_argument("--corruptions", nargs="+",
                   default=["gaussian_blur", "gaussian_noise", "perspective", "rotation"])
    p.add_argument("--severity", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--feature", choices=["classic", "deep"], default="classic")
    p.add_argument("--reducer", choices=["none", "standardize", "pca"], default="standardize")
    p.add_argument("--detector", choices=["knn", "coreset"], default="knn")
    p.add_argument("--no-pixel", action="store_true")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--output-dir", default="./results/evaluation/isolated")
    args = p.parse_args()

    config = load_config(args.config)
    root = config.get("dataset_root", "./MVTecAD")
    resize = int(config.get("resize_size", 256))
    crop = int(config.get("crop_size", 224))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_kwargs = (
        dict(config.get("classic", {})) if args.feature == "classic"
        else {"device": device, "layers": tuple(config.get("deep_layers", ("layer2", "layer3"))),
              "scales": tuple(config.get("deep_scales", (1.0,)))}
    )
    pipe_cfg = {"feature": args.feature, "feature_kwargs": feature_kwargs,
                "reducer": args.reducer, "detector": args.detector}
    study = {"feature": args.feature, "reducer": args.reducer, "detector": args.detector,
             "severity": args.severity, "corruptions": args.corruptions}
    out_dir = Path(args.output_dir) / _sid(json.dumps(study, sort_keys=True))
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[isolated] {len(args.categories)} cats x {len(args.corruptions)} corruptions -> {out_dir}")

    for name in args.corruptions:
        for cat in args.categories:
            set_seed(args.seed)
            configure_determinism()
            letterbox = bool(config.get("letterbox_objects", True)) and cat in OBJECT_CATEGORIES
            common = dict(
                resize_size=resize, crop_size=crop, letterbox=letterbox,
                augment_profile="standard", augment_strength=args.severity,
                augmentation_policy="per_type",
                preprocess_steps=tuple(config.get("preprocess_steps", ())), seed=args.seed,
            )
            full_train = MVTecDataset(root, cat, split="train", augment=False, **common)
            train_idx, val_idx = train_val_indices(len(full_train), 0.2, seed=args.seed + 7)
            train_ds = MVTecDataset(root, cat, split="train", augment=True,
                                    single_corruption=name, indices=train_idx, **common)
            val_ds = MVTecDataset(root, cat, split="train", augment=False, indices=val_idx, **common)
            test_ds = MVTecDataset(root, cat, split="test", augment=False, **common)

            pipe = build_pipeline(pipe_cfg)
            pipe.fit([train_ds[i] for i in range(len(train_ds))], n_jobs=args.n_jobs)

            val_pairs = [_corrupt_sample(val_ds, val_ds[i], i, name, args.severity, args.seed) for i in range(len(val_ds))]
            val_scores = [float(sc) for sc, _ in pipe.score_many([p[0] for p in val_pairs], n_jobs=args.n_jobs)]
            threshold = percentile_threshold(val_scores, float(config.get("threshold_percentile", 95.0)))

            def evaluate(ds, corrupt: bool) -> Dict[str, Any]:
                if corrupt:
                    pairs = [_corrupt_sample(ds, ds[i], i, name, args.severity, args.seed) for i in range(len(ds))]
                    samples = [p[0] for p in pairs]
                    masks = [p[1] for p in pairs]
                else:
                    samples = [ds[i] for i in range(len(ds))]
                    masks = [ds.get_mask(i) for i in range(len(ds))]
                scored = pipe.score_many(samples, n_jobs=args.n_jobs)
                y = [int(s["label"]) for s in samples]
                scores = [float(sc) for sc, _ in scored]
                entry = {
                    "auroc": float(image_auroc(y, scores)),
                    "f1_operational": f1_at_threshold(y, scores, threshold),
                    "balanced_accuracy": balanced_accuracy_at_threshold(y, scores, threshold),
                    "fpr_test_normals": _fpr(y, scores, threshold),
                }
                if not args.no_pixel:
                    maps = [upsample_score_map(np.asarray(ps, np.float32), _grid(len(ps)), (crop, crop))
                            for _, ps in scored]
                    entry["pixel_auroc"] = float(pixel_auroc(maps, masks))
                    entry["aupro"] = float(aupro(maps, masks, fpr_limit=0.3, n_thresholds=50))
                return entry

            entry = {"corruption": name, "category": cat,
                     "corrupted_test": evaluate(test_ds, True),
                     "clean_test": evaluate(test_ds, False)}
            save_json({"study": study, "result": entry}, str(out_dir / f"{name}_{cat}.json"))
            print(f"  {name} {cat}: corrupted AUROC={entry['corrupted_test']['auroc']:.4f} "
                  f"(clean {entry['clean_test']['auroc']:.4f})")

    print(f"[isolated] wrote {out_dir}")


if __name__ == "__main__":
    main()
