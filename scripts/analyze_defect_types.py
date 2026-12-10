"""Defect-type error analysis for the full 15-category benchmark.

Reads the per-run outputs of ``scripts.run_experiments`` under
``results/full15/<category>/metrics_detailed.json``. The pipeline stores
``per_defect_auroc`` for every model at run time (``src/evaluate.py``), so this
script aggregates those values rather than duplicating the metric definition.
The test split is re-enumerated only to count images per defect type and to
check that the stored predictions still line up with it; a stored value that
disagrees with the re-computation aborts the run. Categories are macro-averaged
per type, so types that occur in one category are marked as such.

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

MODELS = [
    "Classic (LBP+GLCM+HOG+Gabor+HSV)",
    "WideResNet-50 (1536D)",
    "WideResNet-50 + PCA (128D)",
    "WideResNet-50 + PCA (64D)",
]
SHORT_NAMES = {
    "Classic (LBP+GLCM+HOG+Gabor+HSV)": "Classic",
    "WideResNet-50 (1536D)": "Deep",
    "WideResNet-50 + PCA (128D)": "PCA-128",
    "WideResNet-50 + PCA (64D)": "PCA-64",
}
TOLERANCE = 1e-9


def _recompute(y: np.ndarray, scores: Any, types: np.ndarray, defect_type: str) -> float:
    """Image AUROC of one defect type against all normal test images."""
    anomaly = y == 1
    keep = (~anomaly) | (types == defect_type)
    return float(image_auroc(y[keep], np.asarray(scores, dtype=np.float64)[keep]))


def main() -> None:
    p = argparse.ArgumentParser(description="AUROC by defect type (macro over categories).")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--dataset-root", default=None, help="overrides the config dataset root")
    p.add_argument("--results-dir", default="./results/full15")
    p.add_argument("--output", default=None, help="defaults to <results-dir>/defect_type_analysis.json")
    args = p.parse_args()

    config = {} if args.dataset_root else load_config(args.config)
    root = args.dataset_root or config.get("dataset_root", "./MVTecAD")
    results_dir = Path(args.results_dir)
    output = Path(args.output) if args.output else results_dir / "defect_type_analysis.json"

    files = sorted(results_dir.glob("*/metrics_detailed.json"))
    if not files:
        raise SystemExit(f"no */metrics_detailed.json under {results_dir}")

    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    for path in files:
        data = json.loads(path.read_text())
        for cat, entry in data.get("results", {}).items():
            ds = MVTecDataset(root, cat, split="test")
            y = np.asarray(entry["y_true"], dtype=int)
            labels = np.asarray([s["label"] for s in ds.samples], dtype=int)
            if y.shape != labels.shape or not np.array_equal(y, labels):
                raise ValueError(
                    f"{cat}: stored labels do not match the dataset enumeration "
                    f"(results may come from a different split)"
                )
            types = np.asarray([s["defect_type"] for s in ds.samples])

            expected_types = set(types[y == 1].tolist())
            for model in MODELS:
                stored_map = entry.get("models", {}).get(model, {}).get("per_defect_auroc", {})
                if stored_map and set(stored_map) != expected_types:
                    raise ValueError(
                        f"{cat}/{model}: stored defect types {sorted(stored_map)} do not match "
                        f"the dataset {sorted(expected_types)}"
                    )

            for defect_type in sorted(expected_types):
                n_anomaly = int(((y == 1) & (types == defect_type)).sum())
                if n_anomaly < 2:
                    skipped.append({"category": cat, "defect_type": defect_type, "n_anomaly": n_anomaly})
                    continue
                for model in MODELS:
                    scores = entry.get("models", {}).get(model, {}).get("scores")
                    if scores is None:
                        raise ValueError(f"{cat}: scores for {model!r} are missing")
                    recomputed = _recompute(y, scores, types, defect_type)
                    stored = entry["models"][model].get("per_defect_auroc", {}).get(defect_type)
                    if stored is not None and abs(stored - recomputed) > TOLERANCE:
                        raise ValueError(
                            f"{cat}/{defect_type}/{model}: stored {stored:.6f} != recomputed "
                            f"{recomputed:.6f}"
                        )
                    rows.append({
                        "category": cat,
                        "model": model,
                        "defect_type": defect_type,
                        "n_anomaly": n_anomaly,
                        "auroc": float(recomputed if stored is None else stored),
                        "source": "recomputed" if stored is None else "pipeline",
                    })

    if not rows:
        raise SystemExit(f"no defect-type rows produced from {results_dir}")

    macro: Dict[str, Dict[str, Any]] = {}
    by_type: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[row["defect_type"]].append(row)
    for defect_type, items in sorted(by_type.items()):
        cats = sorted({r["category"] for r in items})
        macro[defect_type] = {
            "n_categories": len(cats),
            "categories": cats,
            "single_category": len(cats) == 1,
            "models": {},
        }
        for model in MODELS:
            vals = [r["auroc"] for r in items if r["model"] == model]
            if len(vals) != len(cats):
                raise ValueError(f"{defect_type}/{model}: {len(vals)} values for {len(cats)} categories")
            macro[defect_type]["models"][model] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "n": len(vals),
            }

    out = {
        "generated_by": "scripts.analyze_defect_types",
        "inputs": {
            "files": [str(p) for p in files],
            "dataset_root": str(root),
            "n_categories": len({r["category"] for r in rows}),
        },
        "skipped": skipped,
        "per_category": rows,
        "macro_by_type": macro,
    }
    output.write_text(json.dumps(out, indent=2))

    header = " ".join(f"{SHORT_NAMES[m]:>9s}" for m in MODELS)
    print(f"{'defect type':24s} {'cats':>4s} {header}")
    for defect_type, entry in macro.items():
        cells = " ".join(f"{entry['models'][m]['mean']:9.3f}" for m in MODELS)
        print(f"{defect_type:24s} {entry['n_categories']:4d} {cells}")
    print(f"[defect-type] {len(rows)} rows, {len(macro)} types, {len(skipped)} skipped")
    print(f"[defect-type] wrote {output}")


if __name__ == "__main__":
    main()
