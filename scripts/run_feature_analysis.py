"""Feature analysis (R4 clustering, R5 automated feature selection).

- **R4 (clustering):** per category, classic patch features are projected with
  PCA and ICA and clustered with k-means (k=2); adjusted Rand index and
  silhouette against the normal/defective labels are reported as descriptive
  separability measures. Clustering and projections are unsupervised; labels are
  used only to score the result.
- **R5 (feature selection):** classic patch features are pooled per image
  (mean+max). A random forest is fitted with stratified 5-fold cross-validation;
  feature importances are averaged over folds and a classifier is retrained on
  the top-k features. This is a *supervised analysis* (it uses test labels to
  rank/score features) and is **not** used to fit the one-class detector; it is
  reported as a feature-relevance study.

Example:
    python -m scripts.run_feature_analysis --tasks selection clustering \
        --categories carpet leather bottle metal_nut --output-dir results/feature_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import FastICA, PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from src.classic_features import extract_classic_patch_descriptors
from src.dataset import MVTecDataset
from src.experiment import configure_determinism, load_config, save_json, set_seed

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}
DEV_CATEGORIES = ["carpet", "leather", "bottle", "metal_nut"]


def _ds(config: Dict[str, Any], category: str, split: str, seed: int) -> MVTecDataset:
    return MVTecDataset(
        config.get("dataset_root", "./MVTecAD"), category, split=split, augment=False,
        resize_size=int(config.get("resize_size", 256)),
        crop_size=int(config.get("crop_size", 224)),
        letterbox=bool(config.get("letterbox_objects", True)) and category in OBJECT_CATEGORIES,
        augment_profile=str(config.get("augment_profile", "standard")),
        augment_strength=float(config.get("augment_strength", 0.5)),
        augmentation_policy=str(config.get("augmentation_policy", "per_type")),
        preprocess_steps=tuple(config.get("preprocess_steps", ())),
        seed=seed,
    )


def _extract(ds: MVTecDataset, idx: int, classic_kwargs: Dict[str, Any]) -> np.ndarray:
    sample = ds[idx]
    return extract_classic_patch_descriptors(sample["classic_gray"], rgb_img=sample["classic_rgb"], **classic_kwargs)


def _pool(features: np.ndarray) -> np.ndarray:
    return np.concatenate([features.mean(axis=0), features.max(axis=0)])


def run_selection(config, categories, max_train, seed, n_jobs, out_dir) -> Dict[str, Any]:
    classic = dict(config.get("classic", {}))
    rng = np.random.RandomState(seed)
    results = {}
    for cat in categories:
        train_ds = _ds(config, cat, "train", seed)
        test_ds = _ds(config, cat, "test", seed)
        train_idx = np.arange(len(train_ds))
        if len(train_idx) > max_train:
            train_idx = np.sort(rng.choice(train_idx, max_train, replace=False))
        tr_feats = Parallel(n_jobs=n_jobs)(delayed(_extract)(train_ds, int(i), classic) for i in train_idx)
        te_feats = Parallel(n_jobs=n_jobs)(delayed(_extract)(test_ds, int(i), classic) for i in range(len(test_ds)))
        X_train = np.vstack([_pool(f) for f in tr_feats])
        X_test = np.vstack([_pool(f) for f in te_feats])
        y_train = np.zeros(len(X_train), dtype=int)
        y_test = np.array([int(s["label"]) for s in test_ds.samples], dtype=int)
        X = np.vstack([X_train, X_test])
        y = np.concatenate([y_train, y_test])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        importances = []
        for tr, _ in skf.split(X, y):
            forest = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=n_jobs)
            forest.fit(X[tr], y[tr])
            importances.append(forest.feature_importances_)
        importance = np.mean(importances, axis=0)
        order = np.argsort(-importance)

        topk_rows = []
        for k in (5, 10, 25, 50, X.shape[1]):
            sel = order[:k]
            forest = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=n_jobs)
            proba = cross_val_predict(forest, X[:, sel], y, cv=skf, method="predict_proba")[:, 1]
            pred = (proba >= 0.5).astype(int)
            topk_rows.append({
                "k": int(k),
                "accuracy": float((pred == y).mean()),
                "auroc": float(roc_auc_score(y, proba)),
            })
        results[cat] = {
            "n_features": int(X.shape[1]),
            "n_images": int(X.shape[0]),
            "top_k": topk_rows,
            "top_15_features": [int(i) for i in order[:15]],
            "importance_top15": [float(importance[i]) for i in order[:15]],
        }
        print(f"[selection] {cat}: top-k acc={topk_rows[0]['accuracy']:.3f} auroc={topk_rows[0]['auroc']:.3f} (k=5)")
    save_json({"task": "selection", "categories": categories, "results": results},
              str(out_dir / "feature_selection.json"))
    return results


def run_clustering(config, categories, max_train, max_points, seed, n_jobs, out_dir) -> Dict[str, Any]:
    classic = dict(config.get("classic", {}))
    rng = np.random.RandomState(seed)
    results = {}
    for cat in categories:
        train_ds = _ds(config, cat, "train", seed)
        test_ds = _ds(config, cat, "test", seed)
        train_idx = np.arange(len(train_ds))
        if len(train_idx) > max_train:
            train_idx = np.sort(rng.choice(train_idx, max_train, replace=False))
        feats, labels = [], []
        tr_feats = Parallel(n_jobs=n_jobs)(delayed(_extract)(train_ds, int(i), classic) for i in train_idx)
        for f in tr_feats:
            feats.append(f); labels.extend([0] * len(f))
        for i in range(len(test_ds)):
            f = _extract(test_ds, i, classic)
            mask = test_ds.get_mask(i)
            grid = int(round(np.sqrt(len(f))))
            if grid * grid != len(f):
                continue
            # per-patch mask coverage is approximated on the patch grid
            step = max(1, mask.shape[0] // grid)
            cov = mask[: grid * step : step, : grid * step : step]
            cov = np.asarray(cov, dtype=np.float32).reshape(grid, grid)
            lab = np.zeros(len(f), dtype=int)
            if int(test_ds.samples[i]["label"]) == 1:
                lab = (cov.reshape(-1) >= 0.25).astype(int)
            feats.append(f); labels.extend(lab.tolist())
        X = np.vstack(feats)
        y = np.asarray(labels, dtype=int)
        if len(X) > max_points:
            sel = rng.choice(len(X), max_points, replace=False)
            X, y = X[sel], y[sel]
        Xs = StandardScaler().fit_transform(X)
        pca = PCA(n_components=2, random_state=seed).fit_transform(Xs)
        ica = FastICA(n_components=2, random_state=seed, max_iter=500).fit_transform(Xs)
        row = {"n_patches": int(len(X)), "defective_share": float(y.mean())}
        for name, Z in (("pca", pca), ("ica", ica)):
            km = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(Z)
            row[f"{name}_ari"] = float(adjusted_rand_score(y, km.labels_))
            row[f"{name}_silhouette"] = float(silhouette_score(Z, km.labels_)) if len(set(km.labels_)) > 1 else float("nan")
        results[cat] = row
        print(f"[clustering] {cat}: PCA ARI={row['pca_ari']:.3f} ICA ARI={row['ica_ari']:.3f}")
    save_json({"task": "clustering", "categories": categories, "results": results},
              str(out_dir / "clustering.json"))
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="R4 clustering and R5 feature selection (classic features).")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--tasks", nargs="+", choices=["selection", "clustering"], default=["selection", "clustering"])
    p.add_argument("--categories", nargs="*", default=DEV_CATEGORIES)
    p.add_argument("--max-train", type=int, default=150)
    p.add_argument("--max-points", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--output-dir", default="./results/feature_analysis")
    args = p.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)
    configure_determinism()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if "selection" in args.tasks:
        run_selection(config, args.categories, args.max_train, args.seed, args.n_jobs, out_dir)
    if "clustering" in args.tasks:
        run_clustering(config, args.categories, args.max_train, args.max_points, args.seed, args.n_jobs, out_dir)
    print(f"[feature-analysis] wrote {out_dir}")


if __name__ == "__main__":
    main()
