"""Defect-size error analysis for the full 15-category benchmark.

Reads ``results/full15/<category>/metrics_detailed.json`` (per-image scores are
stored) and groups the anomalous test images into defect-size terciles computed
from the ground-truth masks. For each tercile it recomputes image AUROC using
all normal test images plus the anomalies of that tercile, so the numbers show
whether detection degrades on small defects.

Example:
    python -m scripts.analyze_defect_size --results-dir results/full15 \
        --output results/full15/size_analysis.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.dataset import MVTecDataset
from src.experiment import load_config
from src.metrics import image_auroc

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}
MODELS = [
    "Classic (LBP+GLCM+HOG+Gabor+HSV)",
    "WideResNet-50 (1536D)",
    "WideResNet-50 + PCA (128D)",
    "WideResNet-50 + PCA (64D)",
]


def _mask_fraction(ds: MVTecDataset, index: int) -> float:
    mask = ds.get_mask(index)
    return float(np.asarray(mask, dtype=np.float32).mean())


def main() -> None:
    p = argparse.ArgumentParser(description="AUROC by defect-size tercile.")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--results-dir", default="./results/full15")
    p.add_argument("--output", default="./results/full15/size_analysis.json")
    args = p.parse_args()

    config = load_config(args.config)
    root = config.get("dataset_root", "./MVTecAD")
    resize = int(config.get("resize_size", 256))
    crop = int(config.get("crop_size", 224))

    rows: List[Dict[str, Any]] = []
    for path in sorted(Path(args.results_dir).glob("*/metrics_detailed.json")):
        data = json.loads(path.read_text())
        for cat, entry in data.get("results", {}).items():
            ds = MVTecDataset(
                root, cat, split="test", augment=False,
                resize_size=resize, crop_size=crop,
                letterbox=bool(config.get("letterbox_objects", True)) and cat in OBJECT_CATEGORIES,
                augment_profile=str(config.get("augment_profile", "standard")),
                augmentation_policy=str(config.get("augmentation_policy", "per_type")),
            )
            y = np.asarray(entry["y_true"], dtype=int)
            areas = np.asarray([_mask_fraction(ds, i) for i in range(len(ds))], dtype=np.float64)
            anomaly = y == 1
            small_thr, large_thr = np.quantile(areas[anomaly], [1 / 3, 2 / 3])
            for model in MODELS:
                scores = entry["models"].get(model, {}).get("scores")
                if scores is None:
                    continue
                scores = np.asarray(scores, dtype=np.float64)
                for name, sel in (
                    ("small", anomaly & (areas <= small_thr)),
                    ("medium", anomaly & (areas > small_thr) & (areas <= large_thr)),
                    ("large", anomaly & (areas > large_thr)),
                ):
                    keep = (~anomaly) | sel
                    if sel.sum() < 2:
                        continue
                    rows.append({
                        "category": cat, "model": model, "tercile": name,
                        "n_anomaly": int(sel.sum()),
                        "auroc": float(image_auroc(y[keep], scores[keep])),
                    })

    out: Dict[str, Any] = {"per_category": rows, "macro": {}}
    for model in MODELS:
        out["macro"][model] = {}
        for tercile in ("small", "medium", "large"):
            vals = [r["auroc"] for r in rows if r["model"] == model and r["tercile"] == tercile]
            if vals:
                out["macro"][model][tercile] = {
                    "mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals),
                }
    Path(args.output).write_text(json.dumps(out, indent=2))

    print(f"{'model':42s} {'small':>7s} {'medium':>7s} {'large':>7s}")
    for model in MODELS:
        m = out["macro"][model]
        if not m:
            continue
        print(f"{model:42s} " + " ".join(
            f"{m.get(t, {}).get('mean', float('nan')):7.4f}" for t in ("small", "medium", "large")
        ))
    print(f"[size] wrote {args.output}")


if __name__ == "__main__":
    main()
