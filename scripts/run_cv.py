"""Leakage-free cross-validation over the normal training split (R1).

For each category and seed, the normal training images are split into k folds.
For every fold the memory bank is rebuilt on the complement and evaluated on the
**fixed official test set**; the anomaly threshold is taken from the held-out
normal fold (never from test anomalies). This measures sensitivity to the
normal training subset without touching test labels for tuning.

Example:
    python -m scripts.run_cv --categories carpet bottle metal_nut --seeds 42 43 --folds 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from src.dataset import MVTecDataset
from src.experiment import configure_determinism, kfold_indices, load_config, save_json, set_seed
from src.metrics import aupro, image_auroc, pixel_auroc, upsample_score_map
from src.pipeline import build_pipeline
from src.thresholds import balanced_accuracy_at_threshold, f1_at_threshold, percentile_threshold
from src import registry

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
        raise ValueError(f"Patch score count {num_patches} is not a perfect square")
    return side, side


def _fpr(y_true, scores, threshold) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=np.float64)
    normals = y == 0
    return float((s[normals] >= threshold).mean()) if normals.any() else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-validation over the normal training split.")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--categories", nargs="*", default=DEV_CATEGORIES)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--feature", choices=["classic", "deep"], default="classic")
    p.add_argument("--reducer", choices=["none", "standardize", "pca"], default="standardize")
    p.add_argument("--detector", choices=["knn", "coreset"], default="knn")
    p.add_argument("--threshold-percentile", type=float, default=95.0)
    p.add_argument("--no-pixel", action="store_true")
    p.add_argument("--cache-features", action="store_true", default=True,
                   help="extract patch features once per (category, seed) and reuse them across folds")
    p.add_argument("--no-cache-features", dest="cache_features", action="store_false")
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--detector-device", choices=["auto", "cpu"], default="auto",
                   help="Device for the 1-NN bank. 'auto' uses CUDA when available: the deep "
                        "bank holds ~1 GB of float32 patches and dominates runtime.")
    p.add_argument("--output-dir", default="./results/evaluation/cv")
    args = p.parse_args()

    config = load_config(args.config)
    root = config.get("dataset_root", "./MVTecAD")
    resize = int(config.get("resize_size", 256))
    crop = int(config.get("crop_size", 224))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector_device = device if args.detector_device == "auto" else torch.device("cpu")

    feature_kwargs = (
        dict(config.get("classic", {})) if args.feature == "classic"
        else {"device": device, "layers": tuple(config.get("deep_layers", ("layer2", "layer3"))),
              "scales": tuple(config.get("deep_scales", (1.0,)))}
    )
    pipe_cfg = {
        "feature": args.feature, "feature_kwargs": feature_kwargs,
        "reducer": args.reducer, "detector": args.detector,
    }
    # Components for the cached path (same classes build_pipeline uses).
    extractor = registry.get(registry.EXTRACTORS, args.feature)(**feature_kwargs)
    reducer_factory = registry.get(registry.REDUCERS, args.reducer)
    detector_cls = registry.get(registry.DETECTORS, args.detector)
    study = {
        "feature": args.feature, "reducer": args.reducer, "detector": args.detector,
        "folds": args.folds, "threshold_percentile": args.threshold_percentile,
        "resize_size": resize, "crop_size": crop,
        "augment_profile": config.get("augment_profile"),
        "augmentation_policy": config.get("augmentation_policy"),
        "detector_device": str(detector_device),
    }
    config_hash = _sid(json.dumps(study, sort_keys=True))
    out_dir = Path(args.output_dir) / config_hash
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[cv] config {config_hash} | cats={len(args.categories)} seeds={args.seeds} folds={args.folds}")

    rows: List[Dict[str, Any]] = []
    aggregate: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    # Resume support: reload folds already written by a previous (possibly interrupted) run.
    previous = out_dir / "cv_summary.json"
    done = set()
    if previous.exists():
        try:
            prev = json.loads(previous.read_text())
            for row in prev.get("folds", []):
                key = (row["category"], row["seed"], row["fold"])
                done.add(key)
                rows.append(row)
                for metric, value in row["result"].items():
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        aggregate[row["category"]][metric].append(float(value))
            print(f"[cv] resuming: {len(done)} folds already complete", flush=True)
        except json.JSONDecodeError:
            pass

    for seed in args.seeds:
        for cat in args.categories:
            set_seed(seed)
            configure_determinism()
            letterbox = bool(config.get("letterbox_objects", True)) and cat in OBJECT_CATEGORIES
            ds_common = dict(
                resize_size=resize, crop_size=crop, letterbox=letterbox,
                augment_profile=str(config.get("augment_profile", "standard")),
                augment_strength=float(config.get("augment_strength", 0.5)),
                augmentation_policy=str(config.get("augmentation_policy", "per_type")),
                preprocess_steps=tuple(config.get("preprocess_steps", ())),
                seed=seed,
            )
            full_train = MVTecDataset(root, cat, split="train", augment=True, **ds_common)
            test_ds = MVTecDataset(root, cat, split="test", augment=False, **ds_common)
            test_samples = [test_ds[i] for i in range(len(test_ds))]
            y_true = [int(s["label"]) for s in test_samples]
            masks = None if args.no_pixel else [test_ds.get_mask(i) for i in range(len(test_ds))]

            # Cache per-image patch features once per (category, seed). Augmentation is
            # deterministic per sample index, so the cached train bank is identical to
            # re-extracting inside every fold, and the clean copy is what validation uses.
            cache = None
            if args.cache_features:
                cache = True
                train_aug = extractor.extract_many(
                    [full_train[i] for i in range(len(full_train))], n_jobs=args.n_jobs, stack=False
                )
                train_clean = MVTecDataset(root, cat, split="train", augment=False, **ds_common)
                assert len(train_clean) == len(full_train), "train order must match for caching"
                clean_patches = extractor.extract_many(
                    [train_clean[i] for i in range(len(train_clean))], n_jobs=args.n_jobs, stack=False
                )
                test_patches = extractor.extract_many(test_samples, n_jobs=args.n_jobs, stack=False)

            folds = kfold_indices(len(full_train), n_splits=args.folds, seed=seed)
            all_idx = np.arange(len(full_train))
            for fold_id, val_idx in enumerate(folds):
                if (cat, seed, fold_id) in done:
                    continue
                train_idx = np.setdiff1d(all_idx, val_idx)

                if cache is not None:
                    bank = np.vstack([train_aug[i] for i in train_idx])
                    reducer = reducer_factory()
                    reduced = reducer.fit_transform(bank)
                    bank_tensor = torch.from_numpy(np.ascontiguousarray(reduced)).to(detector_device)
                    detector = detector_cls(bank_tensor)
                    val_scores = []
                    for i in val_idx:
                        sc, _ = detector.score(torch.from_numpy(np.ascontiguousarray(reducer.transform(clean_patches[int(i)]))))
                        val_scores.append(float(sc))
                    scores, patch_scores = [], []
                    for patches in test_patches:
                        sc, ps = detector.score(torch.from_numpy(np.ascontiguousarray(reducer.transform(patches))))
                        scores.append(float(sc))
                        patch_scores.append(np.asarray(ps, dtype=np.float32))
                else:
                    train_ds = MVTecDataset(root, cat, split="train", augment=True, indices=train_idx, **ds_common)
                    val_ds = MVTecDataset(root, cat, split="train", augment=False, indices=val_idx, **ds_common)

                    pipe = build_pipeline(pipe_cfg)
                    pipe.fit([train_ds[i] for i in range(len(train_ds))], n_jobs=args.n_jobs)
                    val_scores = [float(sc) for sc, _ in pipe.score_many([val_ds[i] for i in range(len(val_ds))], n_jobs=args.n_jobs)]
                    scored = pipe.score_many(test_samples, n_jobs=args.n_jobs)
                    scores = [float(sc) for sc, _ in scored]
                    patch_scores = [np.asarray(ps, dtype=np.float32) for _, ps in scored]

                threshold = percentile_threshold(val_scores, args.threshold_percentile)

                entry: Dict[str, Any] = {
                    "auroc": float(image_auroc(y_true, scores)),
                    "f1_operational": f1_at_threshold(y_true, scores, threshold),
                    "balanced_accuracy": balanced_accuracy_at_threshold(y_true, scores, threshold),
                    "fpr_test_normals": _fpr(y_true, scores, threshold),
                    "threshold": threshold,
                }
                if masks is not None:
                    maps = [upsample_score_map(ps, _grid(len(ps)), (crop, crop)) for ps in patch_scores]
                    entry["pixel_auroc"] = float(pixel_auroc(maps, masks))
                    entry["aupro"] = float(aupro(maps, masks, fpr_limit=0.3, n_thresholds=50))
                rows.append({"category": cat, "seed": seed, "fold": fold_id, "result": entry})
                for metric, value in entry.items():
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        aggregate[cat][metric].append(float(value))
                print(f"  {cat} seed={seed} fold={fold_id}: AUROC={entry['auroc']:.4f} F1op={entry['f1_operational']['f1']:.4f}", flush=True)
                # Checkpoint after every fold so a restart never loses completed work.
                save_json(
                    {"config_hash": config_hash, "study": study, "folds": rows,
                     "summary": {c: {m: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
                                     for m, v in ms.items()} for c, ms in aggregate.items()}},
                    str(out_dir / "cv_summary.json"),
                )

    summary = {}
    for cat, metrics in aggregate.items():
        summary[cat] = {m: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)} for m, v in metrics.items()}
    save_json({"config_hash": config_hash, "study": study, "folds": rows, "summary": summary},
              str(out_dir / "cv_summary.json"))
    print(f"[cv] wrote {out_dir / 'cv_summary.json'}")


if __name__ == "__main__":
    main()
