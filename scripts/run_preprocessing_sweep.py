"""Preprocessing sweep with leakage-free validation (P0/P1 tooling).

For each (category, seed, config): fit on normal train, pick the anomaly
threshold on a **normal-only validation split**, then evaluate on the official
test split. Saves one JSON per run under ``results/preprocessing/<config_hash>/``.

Example (fast, classic):
    python -m scripts.run_preprocessing_sweep --split dev --feature classic \
        --reducer standardize --detector knn --seeds 42 --augmentation-policy per_type --no-pixel

Example (deep):
    python -m scripts.run_preprocessing_sweep --split dev --feature deep \
        --detector knn --seeds 42 43 44 --no-pixel

Example (clean vs corrupted, geometric included; masks follow the image):
    python -m scripts.run_preprocessing_sweep --split dev --seeds 42 \
        --test-corruptions gaussian_blur gaussian_noise perspective rotation

``--threshold-percentile`` and ``--augmentation-policy`` default to the values in
``--config`` (``threshold_percentile`` / ``augmentation_policy``). Note that runs
before this change used a hard-coded 99th percentile and the ``global`` policy
unless the flags were passed explicitly (their JSONs record the value used).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image

from src.corruption import AVAILABLE_CORRUPTIONS, GEOMETRIC_CORRUPTIONS, apply_corruption_pair
from src.enhancement import apply_preprocess_steps
from src.dataset import MVTecDataset
from src.experiment import configure_determinism, load_config, save_json, set_seed
from src.metrics import aupro, image_auroc, pixel_auroc, upsample_score_map
from src.pipeline import build_pipeline
from src.splits import train_val_indices
from src.thresholds import (
    balanced_accuracy_at_threshold,
    f1_at_threshold,
    oracle_f1,
    percentile_threshold,
)

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}
# Geometric corruptions (``GEOMETRIC_CORRUPTIONS``, imported) move pixels; the test
# masks are transformed with the same parameters via ``apply_corruption_pair``.

DEV_CATEGORIES = ["carpet", "leather", "bottle", "metal_nut"]
HELDOUT_CATEGORIES = [
    "grid", "tile", "wood",
    "cable", "capsule", "hazelnut", "pill", "screw", "toothbrush", "transistor", "zipper",
]


def _sid(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, torch.device):
        return str(obj)
    return obj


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


def _grid_from_len(num_patches: int):
    side = int(round(np.sqrt(num_patches)))
    if side * side != num_patches:
        raise ValueError(f"Patch score count {num_patches} is not a perfect square")
    return side, side


def _test_normal_fpr(y_true: List[int], scores: List[float], threshold: float) -> float:
    """False-positive rate on the *test normals* at a fixed threshold.

    A validation percentile ``p`` targets an FPR of ``(100 - p) / 100``; comparing
    with this observed value measures how well the threshold transfers to test.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    normals = y == 0
    if not normals.any():
        return float("nan")
    return float((s[normals] >= float(threshold)).mean())


def _corrupt_sample(test_ds: MVTecDataset, sample: Dict[str, Any], mask: np.ndarray,
                    name: str, severity: float, rng: np.random.RandomState):
    """Corrupt one test sample at acquisition time.

    The corruption is applied to the spatially transformed image *before* the
    restoration chain (``preprocess_steps``), mirroring a real camera: the photo
    is degraded first and restored afterwards. Test samples are never augmented,
    so for configs without restoration this equals corrupting ``classic_rgb``.
    Returns ``(corrupted_sample, aligned_mask)``.
    """
    img = test_ds.base_transform(Image.open(sample["path"]).convert("RGB"))
    img, mask = apply_corruption_pair(img, mask, name, severity, rng)
    if test_ds.preprocess_steps:
        img = apply_preprocess_steps(img, test_ds.preprocess_steps)
    cs = dict(sample)
    cs["classic_rgb"] = np.asarray(img, dtype=np.uint8)
    cs["classic_gray"] = np.asarray(img.convert("L"), dtype=np.uint8)
    if "deep_tensor" in sample:
        cs["deep_tensor"] = test_ds.deep_transform(img)
    return cs, mask


def _categories(args, config) -> List[str]:
    if args.categories:
        return list(args.categories)
    if args.split == "dev":
        return list(DEV_CATEGORIES)
    if args.split == "heldout":
        return list(HELDOUT_CATEGORIES)
    return list(config.get("categories", DEV_CATEGORIES + HELDOUT_CATEGORIES))


def main() -> None:
    p = argparse.ArgumentParser(description="Preprocessing sweep (validation-thresholded).")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--categories", nargs="*", default=None)
    p.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--feature", choices=["classic", "deep"], default="classic")
    p.add_argument("--reducer", choices=["none", "standardize", "pca"], default="standardize")
    p.add_argument("--reducer-kwargs", default="{}")
    p.add_argument("--detector", choices=["knn", "coreset"], default="knn")
    p.add_argument("--detector-kwargs", default="{}")
    p.add_argument("--resize-size", type=int, default=None)
    p.add_argument("--crop-size", type=int, default=None)
    p.add_argument("--letterbox", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--letterbox-fill", type=int, default=0)
    p.add_argument("--augment-profile", choices=["config", "none", "standard", "industrial"], default="config")
    p.add_argument("--augmentation-policy", choices=["global", "per_type"], default=None,
                   help="default: config 'augmentation_policy' (global if absent)")
    p.add_argument("--restoration", nargs="*", default=None)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--threshold-percentile", type=float, default=None,
                   help="validation percentile for the operational threshold "
                        "(default: config 'threshold_percentile', 99 if absent)")
    p.add_argument("--threshold-percentiles", nargs="*", type=float, default=None,
                   help="evaluate several validation percentiles in one pass (e.g. 90 95 97 99)")
    p.add_argument("--no-pixel", action="store_true")
    p.add_argument("--validate", action="store_true", help="run dataset integrity checks first")
    p.add_argument("--test-corruptions", nargs="*", default=[],
                   help="apply corruptions to the test set; geometric ones also "
                        "transform the masks (perspective, rotation, translate, zoom_crop)")
    p.add_argument("--corruption-severities", nargs="*", type=float, default=[0.3, 0.6])
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--detector-device", choices=["auto", "cpu"], default="auto",
                   help="Device for the 1-NN memory bank. 'auto' uses CUDA when available; "
                        "a CPU bank over deep patches dominates the runtime. Not part of the "
                        "config hash: the device does not change the result (verified in run_cv).")
    p.add_argument("--output-dir", default="./results/preprocessing")
    p.add_argument("--resume", action="store_true",
                   help="skip (category, seed) runs whose JSON already exists")
    args = p.parse_args()

    for corr in args.test_corruptions:
        if corr not in AVAILABLE_CORRUPTIONS:
            raise SystemExit(f"Unknown corruption {corr!r}; available: {sorted(AVAILABLE_CORRUPTIONS)}")

    config = load_config(args.config)
    if args.threshold_percentile is None:
        args.threshold_percentile = float(config.get("threshold_percentile", 99.0))
    if args.augmentation_policy is None:
        args.augmentation_policy = str(config.get("augmentation_policy", "global"))
    root = config.get("dataset_root", "./MVTecAD")
    resize = args.resize_size or int(config.get("resize_size", 256))
    crop = args.crop_size or int(config.get("crop_size", 224))
    restoration = tuple(args.restoration) if args.restoration is not None else tuple(config.get("preprocess_steps", ()))

    if args.augment_profile == "config":
        profile = str(config.get("augment_profile", "standard"))
        augment = bool(config.get("augment", True))
    elif args.augment_profile == "none":
        profile, augment = "none", False
    else:
        profile, augment = args.augment_profile, True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_kwargs = (
        dict(config.get("classic", {})) if args.feature == "classic"
        else {"device": device, "layers": tuple(config.get("deep_layers", ("layer2", "layer3"))),
              "scales": tuple(config.get("deep_scales", (1.0,)))}
    )
    base_cfg = {
        "feature": args.feature,
        "feature_kwargs": feature_kwargs,
        "reducer": args.reducer,
        "reducer_kwargs": json.loads(args.reducer_kwargs),
        "detector": args.detector,
        "detector_kwargs": json.loads(args.detector_kwargs),
        "detector_device": str(device) if args.detector_device == "auto" else "cpu",
    }
    study_cfg = {
        "feature": args.feature, "reducer": args.reducer, "detector": args.detector,
        "resize_size": resize, "crop_size": crop, "letterbox": args.letterbox,
        "letterbox_fill": args.letterbox_fill, "augment_profile": profile,
        "augment": augment, "augmentation_policy": args.augmentation_policy,
        "restoration": list(restoration), "val_ratio": args.val_ratio,
        "threshold_percentile": args.threshold_percentile,
        "feature_kwargs": feature_kwargs, "reducer_kwargs": base_cfg["reducer_kwargs"],
        "detector_kwargs": base_cfg["detector_kwargs"],
    }
    config_hash = _sid(json.dumps(_jsonable(study_cfg), sort_keys=True))
    out_dir = Path(args.output_dir) / config_hash
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = _git_commit()

    cats = _categories(args, config)
    print(f"[sweep] config {config_hash} | cats={len(cats)} seeds={args.seeds} feature={args.feature} "
          f"profile={profile} policy={args.augmentation_policy} resize={resize} crop={crop}")
    print(f"[sweep] out={out_dir} commit={commit}")

    n_runs = 0
    n_skipped = 0
    for seed in args.seeds:
        for cat in cats:
            run_path = out_dir / f"{cat}_seed{seed}.json"
            if args.resume and run_path.exists():
                n_skipped += 1
                print(f"  {cat} seed={seed}: exists, skipped (--resume)")
                continue
            t_start = time.perf_counter()
            set_seed(seed)
            configure_determinism()
            letterbox = (
                (args.letterbox == "on")
                or (args.letterbox == "auto" and bool(config.get("letterbox_objects", True)) and cat in OBJECT_CATEGORIES)
            )
            ds_common = dict(
                resize_size=resize, crop_size=crop, letterbox=letterbox,
                augment_profile=profile, augment_strength=float(config.get("augment_strength", 0.5)),
                preprocess_steps=restoration, seed=seed,
                augmentation_policy=args.augmentation_policy, letterbox_fill=args.letterbox_fill,
            )
            full_train = MVTecDataset(root, cat, split="train", augment=augment, **ds_common)
            test_ds = MVTecDataset(root, cat, split="test", augment=False, **ds_common)

            if args.validate:
                rep_train = full_train.validate_integrity(check_masks=False)
                rep_test = test_ds.validate_integrity(check_masks=True)
                if not (rep_train["ok"] and rep_test["ok"]):
                    print(f"[sweep][WARN] integrity {cat}: train_ok={rep_train['ok']} test_ok={rep_test['ok']}")

            train_idx, val_idx = train_val_indices(len(full_train), args.val_ratio, seed=seed + 7)
            train_ds = MVTecDataset(root, cat, split="train", augment=augment, indices=train_idx, **ds_common)
            val_ds = MVTecDataset(root, cat, split="train", augment=False, indices=val_idx, **ds_common)

            pipe = build_pipeline(base_cfg)
            pipe.fit([train_ds[i] for i in range(len(train_ds))], n_jobs=args.n_jobs)

            val_scored = pipe.score_many([val_ds[i] for i in range(len(val_ds))], n_jobs=args.n_jobs)
            val_scores = [float(sc) for sc, _ in val_scored]
            threshold = percentile_threshold(val_scores, args.threshold_percentile)

            test_samples = [test_ds[i] for i in range(len(test_ds))]
            test_scored = pipe.score_many(test_samples, n_jobs=args.n_jobs)
            y_true = [int(s["label"]) for s in test_samples]
            scores = [float(sc) for sc, _ in test_scored]
            patch_scores = [np.asarray(ps, dtype=np.float32) for _, ps in test_scored]

            f1_op = f1_at_threshold(y_true, scores, threshold)
            entry: Dict[str, Any] = {
                "auroc": float(image_auroc(y_true, scores)),
                "f1_operational": f1_op,
                "f1_oracle": oracle_f1(y_true, scores),
                "balanced_accuracy": balanced_accuracy_at_threshold(y_true, scores, threshold),
                "fpr_test_normals": _test_normal_fpr(y_true, scores, threshold),
                "threshold": threshold,
                "threshold_percentile": float(args.threshold_percentile),
                "val_score_mean": float(np.mean(val_scores)),
                # Legacy key name: holds the operational threshold at
                # ``threshold_percentile`` (not necessarily the 99th percentile).
                "val_score_p99": threshold,
                "num_train": len(train_ds), "num_val": len(val_ds), "num_test": len(test_ds),
                "memory_mb": pipe.memory_bytes() / (1024 * 1024),
            }
            percentiles = args.threshold_percentiles or [args.threshold_percentile]
            entry["thresholds"] = {}
            for pct in percentiles:
                thr_pct = percentile_threshold(val_scores, float(pct))
                entry["thresholds"][str(pct)] = {
                    "threshold": thr_pct,
                    "f1_operational": f1_at_threshold(y_true, scores, thr_pct),
                    "balanced_accuracy": balanced_accuracy_at_threshold(y_true, scores, thr_pct),
                    "fpr_test_normals": _test_normal_fpr(y_true, scores, thr_pct),
                }
            masks = None
            if not args.no_pixel:
                masks = [test_ds.get_mask(i) for i in range(len(test_ds))]
                score_maps = [upsample_score_map(ps, _grid_from_len(len(ps)), (crop, crop)) for ps in patch_scores]
                entry["pixel_auroc"] = float(pixel_auroc(score_maps, masks))
                entry["aupro"] = float(aupro(score_maps, masks, fpr_limit=0.3, n_thresholds=50))

            if args.test_corruptions:
                entry["corrupted"] = {}
                for corr in args.test_corruptions:
                    for sev in args.corruption_severities:
                        corrupted, c_masks = [], []
                        for i, sample in enumerate(test_samples):
                            rng = np.random.RandomState(seed * 100000 + i)
                            base_mask = masks[i] if masks is not None else np.zeros((crop, crop), np.float32)
                            cs, c_mask = _corrupt_sample(test_ds, sample, base_mask, corr, float(sev), rng)
                            corrupted.append(cs)
                            c_masks.append(c_mask)
                        c_scored = pipe.score_many(corrupted, n_jobs=args.n_jobs)
                        c_y = [int(s["label"]) for s in corrupted]
                        c_scores = [float(sc) for sc, _ in c_scored]
                        c_patch = [np.asarray(ps, dtype=np.float32) for _, ps in c_scored]
                        c_entry = {
                            "auroc": float(image_auroc(c_y, c_scores)),
                            "f1_operational": f1_at_threshold(c_y, c_scores, threshold),
                            "f1_oracle": oracle_f1(c_y, c_scores),
                            "balanced_accuracy": balanced_accuracy_at_threshold(c_y, c_scores, threshold),
                            "fpr_test_normals": _test_normal_fpr(c_y, c_scores, threshold),
                            "geometric": corr in GEOMETRIC_CORRUPTIONS,
                        }
                        if not args.no_pixel:
                            c_maps = [upsample_score_map(ps, _grid_from_len(len(ps)), (crop, crop)) for ps in c_patch]
                            c_entry["pixel_auroc"] = float(pixel_auroc(c_maps, c_masks))
                            c_entry["aupro"] = float(aupro(c_maps, c_masks, fpr_limit=0.3, n_thresholds=50))
                        entry["corrupted"][f"{corr}@{sev}"] = c_entry

            elapsed = time.perf_counter() - t_start
            # Wall time of the whole run (fit + validation + test + corruptions);
            # a coarse cost indicator, not a per-image latency measurement.
            entry["elapsed_s"] = float(elapsed)
            payload = {
                "config_hash": config_hash, "commit": commit, "study": _jsonable(study_cfg),
                "category": cat, "seed": seed, "split": args.split, "result": entry,
            }
            save_json(payload, str(run_path))
            n_runs += 1
            print(f"  {cat} seed={seed}: AUROC={entry['auroc']:.4f} F1op={f1_op['f1']:.4f} "
                  f"F1or={entry['f1_oracle']['f1']:.4f} thr={threshold:.4f}", flush=True)
            # Release the GPU cache between runs: the 1-NN bank of a texture
            # category is ~1 GB and repeated alloc/free fragments a 6 GB card.
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"[sweep] done: {n_runs} runs, {n_skipped} skipped -> {out_dir}")


if __name__ == "__main__":
    main()
