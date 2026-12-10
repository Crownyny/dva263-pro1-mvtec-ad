"""Defect-type error analysis for the full 15-category benchmark.

Reads ``results/full15/<category>/metrics_detailed.json`` (per-image scores are
stored in dataset order) and relabels each test image with its defect type by
re-enumerating the dataset the same way the runner did. For every type it
recomputes image AUROC using all normal test images of the category plus the
anomalies of that type, then macro-averages over the categories in which the
type occurs. Single-category types are reported but flagged, since their mean
has no between-category support.

Example:
    python -m scripts.analyze_defect_types --results-dir results/full15 \
        --output results/full15/defect_type_analysis.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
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


def main() -> None:
    p = argparse.ArgumentParser(description="AUROC by defect type.")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--results-dir", default="./results/full15")
    p.add_argument("--output", default="./results/full15/defect_type_analysis.json")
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
            if len(y) != len(ds):
                raise ValueError(
                    f"{cat}: {len(y)} stored labels but {len(ds)} dataset samples; "
                    "results and dataset ordering disagree"
                )
            types = np.asarray([s["defect_type"] for s in ds.samples])
            anomaly = y == 1
            for defect_type in sorted(set(types[anomaly].tolist())):
                sel = anomaly & (types == defect_type)
                keep = (~anomaly) | sel
                if sel.sum() < 2:
                    continue
                for model in MODELS:
                    scores = entry["models"].get(model, {}).get("scores")
                    if scores is None:
                        continue
                    rows.append({
                        "category": cat,
                        "model": model,
                        "defect_type": defect_type,
                        "n_anomaly": int(sel.sum()),
                        "auroc": float(image_auroc(y[keep], np.asarray(scores)[keep])),
                    })

    macro: Dict[str, Dict[str, Any]] = {}
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[row["defect_type"]].append(row)
    for defect_type, items in sorted(by_type.items()):
        cats = sorted({r["category"] for r in items})
        macro[defect_type] = {"n_categories": len(cats), "categories": cats, "models": {}}
        for model in MODELS:
            vals = [r["auroc"] for r in items if r["model"] == model]
            if not vals:
                continue
            macro[defect_type]["models"][model] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n": len(vals),
            }

    out = {
        "generated_by": "scripts.analyze_defect_types",
        "inputs": {
            "results_glob": str(Path(args.results_dir) / "*/metrics_detailed.json"),
            "dataset_root": str(root),
            "n_categories": len({r["category"] for r in rows}),
        },
        "per_category": rows,
        "macro_by_type": macro,
    }
    Path(args.output).write_text(json.dumps(out, indent=2))

    header = " ".join(f"{m.split(' ')[0][:10]:>10s}" for m in MODELS)
    print(f"{'defect type':24s} {'cats':>4s} {header}")
    for defect_type, entry in macro.items():
        cells = " ".join(
            f"{entry['models'].get(m, {}).get('mean', float('nan')):10.3f}" for m in MODELS
        )
        print(f"{defect_type:24s} {entry['n_categories']:4d} {cells}")
    print(f"[defect-type] wrote {args.output}")


if __name__ == "__main__":
    main()
