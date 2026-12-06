"""Aggregate preprocessing-sweep results into mean/std tables.

Reads the per-run JSONs written by ``scripts.run_preprocessing_sweep`` and writes
``summary.json`` + ``summary.csv`` (one row per config_hash), plus per-category
means. Keeps all runs (no cherry-picking).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

METRICS = {
    "auroc": lambda r: r.get("auroc"),
    "pixel_auroc": lambda r: r.get("pixel_auroc"),
    "aupro": lambda r: r.get("aupro"),
    "f1_operational": lambda r: (r.get("f1_operational") or {}).get("f1"),
    "f1_oracle": lambda r: (r.get("f1_oracle") or {}).get("f1"),
    "balanced_accuracy": lambda r: r.get("balanced_accuracy"),
    "memory_mb": lambda r: r.get("memory_mb"),
}


def _load_runs(results_dir: Path) -> List[Dict[str, Any]]:
    runs = []
    for path in sorted(results_dir.rglob("*.json")):
        if path.name in {"summary.json", "summary.csv"}:
            continue
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if "result" in data and "config_hash" in data:
            runs.append(data)
    return runs


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate preprocessing sweep results.")
    p.add_argument("--results-dir", default="./results/preprocessing")
    p.add_argument("--output", default="./results/preprocessing/summary")
    p.add_argument("--sort-by", choices=sorted(METRICS), default="auroc")
    p.add_argument("--top", type=int, default=10)
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    runs = _load_runs(results_dir)
    if not runs:
        raise SystemExit(f"No sweep runs found under {results_dir}")

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    studies: Dict[str, Dict[str, Any]] = {}
    for run in runs:
        key = run["config_hash"]
        groups[key].append(run)
        studies.setdefault(key, run.get("study", {}))

    rows = []
    detail: Dict[str, Any] = {}
    for key, group in groups.items():
        study = studies[key]
        row: Dict[str, Any] = {"config_hash": key, "n_runs": len(group)}
        for label in ("feature", "reducer", "detector", "resize_size", "crop_size",
                      "augment_profile", "augmentation_policy"):
            row[label] = study.get(label)
        per_category: Dict[str, Dict[str, float]] = {}
        for metric, getter in METRICS.items():
            values = []
            for run in group:
                value = getter(run["result"])
                if value is not None and np.isfinite(value):
                    values.append(float(value))
            row[f"{metric}_mean"] = float(np.mean(values)) if values else float("nan")
            row[f"{metric}_std"] = float(np.std(values)) if values else float("nan")
            row[f"{metric}_n"] = len(values)
        # per-category means for the sort metric
        by_cat: Dict[str, List[float]] = defaultdict(list)
        getter = METRICS[args.sort_by]
        for run in group:
            value = getter(run["result"])
            if value is not None and np.isfinite(value):
                by_cat[run["category"]].append(float(value))
        for cat, vals in by_cat.items():
            per_category[cat] = {"mean": float(np.mean(vals)), "n": len(vals)}
        detail[key] = {"study": study, "per_category": per_category}
        rows.append(row)

    rows.sort(key=lambda r: (r.get(f"{args.sort_by}_mean") is None, -(r.get(f"{args.sort_by}_mean") or -1e9)))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".json").write_text(json.dumps({"rows": rows, "detail": detail}, indent=2))

    fieldnames = list(rows[0].keys())
    with open(output.with_suffix(".csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[analyze] {len(rows)} configs, {len(runs)} runs -> {output.with_suffix('.json')} / .csv")
    print(f"[analyze] top by {args.sort_by}:")
    for row in rows[: args.top]:
        print(f"  {row['config_hash']}  {args.sort_by}={row[f'{args.sort_by}_mean']:.4f}"
              f"±{row[f'{args.sort_by}_std']:.4f}  n={row['n_runs']}  "
              f"feat={row.get('feature')} prof={row.get('augment_profile')} pol={row.get('augmentation_policy')}")


if __name__ == "__main__":
    main()
