"""Aggregate the per-category 15-category benchmark into macro tables.

Reads ``results/full15/<category>/metrics_summary.json`` (written by
``scripts.run_experiments`` one category at a time) and writes
``summary_full15.json`` + ``summary_full15.csv`` with per-model macro means and
texture/object group means.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

TEXTURE = {"carpet", "grid", "leather", "tile", "wood"}
MODELS = [
    "Classic (LBP+GLCM+HOG+Gabor+HSV)",
    "WideResNet-50 (1536D)",
    "WideResNet-50 + PCA (128D)",
    "WideResNet-50 + PCA (64D)",
]


def _num(value: Any) -> float:
    if isinstance(value, dict):
        return float(value.get("f1", float("nan")))
    try:
        return float(value)
    except Exception:
        return float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate the 15-category benchmark.")
    p.add_argument("--results-dir", default="./results/full15")
    p.add_argument("--output", default="./results/full15/summary_full15")
    args = p.parse_args()

    per_model: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    per_model_group: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    per_category: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)

    files = sorted(Path(args.results_dir).glob("*/metrics_summary.json"))
    for path in files:
        data = json.loads(path.read_text())
        for cat, entry in data.get("categories", {}).items():
            group = "texture" if cat in TEXTURE else "object"
            for model, metrics in entry.get("models", {}).items():
                for key in ("auroc", "pixel_auroc", "aupro", "memory_mb", "dim", "f1"):
                    value = metrics.get(key)
                    if value is None:
                        continue
                    value = float(value) if not isinstance(value, dict) else _num(value)
                    if np.isfinite(value):
                        per_model[model][key].append(value)
                        per_model_group[model][group][key].append(value)
                per_category[model][cat] = {
                    "auroc": float(metrics.get("auroc", float("nan"))),
                    "aupro": float(metrics.get("aupro", float("nan"))),
                    "pixel_auroc": float(metrics.get("pixel_auroc", float("nan"))),
                    "f1": _num(metrics.get("f1")),
                }

    summary: Dict[str, Any] = {"n_categories": len(per_category.get(MODELS[0], {})), "models": {}}
    for model in MODELS:
        if model not in per_model:
            continue
        summary["models"][model] = {
            "macro": {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)} for k, v in per_model[model].items()},
            "groups": {
                g: {k: {"mean": float(np.mean(v)), "n": len(v)} for k, v in vals.items()}
                for g, vals in per_model_group[model].items()
            },
            "per_category": per_category[model],
        }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))

    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["model", "n", "auroc", "pixel_auroc", "aupro", "f1", "memory_mb",
                         "texture_auroc", "object_auroc", "texture_aupro", "object_aupro"])
        for model in MODELS:
            if model not in summary["models"]:
                continue
            m = summary["models"][model]
            macro = m["macro"]; groups = m["groups"]
            writer.writerow([
                model, macro.get("auroc", {}).get("n", 0),
                f"{macro.get('auroc', {}).get('mean', float('nan')):.4f}",
                f"{macro.get('pixel_auroc', {}).get('mean', float('nan')):.4f}",
                f"{macro.get('aupro', {}).get('mean', float('nan')):.4f}",
                f"{macro.get('f1', {}).get('mean', float('nan')):.4f}",
                f"{macro.get('memory_mb', {}).get('mean', float('nan')):.1f}",
                f"{groups.get('texture', {}).get('auroc', {}).get('mean', float('nan')):.4f}",
                f"{groups.get('object', {}).get('auroc', {}).get('mean', float('nan')):.4f}",
                f"{groups.get('texture', {}).get('aupro', {}).get('mean', float('nan')):.4f}",
                f"{groups.get('object', {}).get('aupro', {}).get('mean', float('nan')):.4f}",
            ])

    print(f"[full15] {len(files)} category files -> {out.with_suffix('.json')}")
    print(f"{'model':42s} {'AUROC':>7s} {'Pix':>7s} {'AUPRO':>7s} {'F1':>6s} {'MemMB':>8s}")
    for model in MODELS:
        if model not in summary["models"]:
            continue
        macro = summary["models"][model]["macro"]
        print(f"{model:42s} {macro.get('auroc',{}).get('mean',float('nan')):7.4f} "
              f"{macro.get('pixel_auroc',{}).get('mean',float('nan')):7.4f} "
              f"{macro.get('aupro',{}).get('mean',float('nan')):7.4f} "
              f"{macro.get('f1',{}).get('mean',float('nan')):6.4f} "
              f"{macro.get('memory_mb',{}).get('mean',float('nan')):8.1f}")


if __name__ == "__main__":
    main()
