"""Cross-family robustness table: classic vs deep, baseline vs finalist, k seeds.

Reads the per-run JSON files written by ``run_preprocessing_sweep.py
--test-corruptions`` and produces:

1. a macro table (per-category mean, then mean +/- SD over seeds) for every
   condition, metric and (feature, profile) cell;
2. paired Wilcoxon tests of finalist vs baseline, paired over
   (category, seed), Holm-corrected across conditions within each family.

The pairing unit is the (category, seed) cell, not the image: images inside a
category share a memory bank and are not independent.

Example:
    python -m scripts.analyze_robustness_families \
        --classic-dir results/preprocessing/p3_corrupted_geometric \
        --deep-dir results/preprocessing/p3_deep_corrupted_geometric
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.experiment import paired_wilcoxon, save_json

METRICS = ("auroc", "aupro")


def _label(study: Dict[str, Any]) -> str | None:
    profile = study.get("augment_profile")
    policy = study.get("augmentation_policy")
    if profile == "industrial" and policy == "global":
        return "base"
    if profile == "standard" and policy == "per_type":
        return "final"
    return None


def _condition_value(entity: Dict[str, Any], metric: str) -> float | None:
    value = entity.get(metric)
    if isinstance(value, (int, float)) and np.isfinite(value):
        return float(value)
    return None


def load_runs(directory: Path) -> List[Dict[str, Any]]:
    """Collect every per-run JSON; summaries and comparison files are skipped."""
    runs = []
    for path in sorted(directory.glob("*/[a-z]*_seed*.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if "study" not in payload or "result" not in payload:
            continue
        label = _label(payload["study"])
        if label is None:
            continue
        runs.append(
            {
                "category": payload["category"],
                "seed": int(payload["seed"]),
                "feature": payload["study"]["feature"],
                "label": label,
                "result": payload["result"],
                "path": str(path),
            }
        )
    return runs


def collect(runs: List[Dict[str, Any]]) -> Dict[Tuple[str, str, str, str], Dict[Tuple[str, int], float]]:
    """(feature, label, condition, metric) -> {(category, seed): value}."""
    table: Dict[Tuple[str, str, str, str], Dict[Tuple[str, int], float]] = defaultdict(dict)
    for run in runs:
        cells = {"clean": run["result"]}
        for condition, entity in (run["result"].get("corrupted") or {}).items():
            cells[condition] = entity
        for condition, entity in cells.items():
            for metric in METRICS:
                value = _condition_value(entity, metric)
                if value is None:
                    continue
                key = (run["feature"], run["label"], condition, metric)
                table[key][(run["category"], run["seed"])] = value
    return table


def macro_over_categories(
    cells: Dict[Tuple[str, int], float]
) -> List[float]:
    """Collapse categories per seed, keeping one value per seed."""
    by_seed: Dict[int, List[float]] = defaultdict(list)
    for (_, seed), value in cells.items():
        by_seed[seed].append(value)
    return [float(np.mean(v)) for _, v in sorted(by_seed.items())], sorted(by_seed)


def holm(p_values: List[Tuple[str, float]]) -> Dict[str, float]:
    """Holm-Bonferroni correction over a family of tests."""
    ordered = sorted(p_values, key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: Dict[str, float] = {}
    previous = 0.0
    for rank, (name, p) in enumerate(ordered):
        corrected = min(1.0, max(previous, (m - rank) * p))
        adjusted[name] = corrected
        previous = corrected
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classic-dir", default="results/preprocessing/p3_corrupted_geometric")
    parser.add_argument("--deep-dir", default="results/preprocessing/p3_deep_corrupted_geometric")
    parser.add_argument("--output", default="results/preprocessing/robustness_families.json")
    parser.add_argument("--markdown", default=None, help="optional path for a Markdown table")
    args = parser.parse_args()

    runs: List[Dict[str, Any]] = []
    for directory in (Path(args.classic_dir), Path(args.deep_dir)):
        if directory.exists():
            runs.extend(load_runs(directory))
    if not runs:
        raise SystemExit("no runs found; check the two directories")

    table = collect(runs)
    features = sorted({key[0] for key in table})
    conditions = sorted({key[2] for key in table}, key=lambda c: (c != "clean", c))

    summary: Dict[str, Any] = {
        "n_runs": len(runs),
        "features": features,
        "coverage": {},
        "cells": {},
        "tests": {},
        "cross_family": {},
    }

    for feature in features:
        for label in ("base", "final"):
            for metric in METRICS:
                for condition in conditions:
                    cells = table.get((feature, label, condition, metric))
                    if not cells:
                        continue
                    per_seed, seeds = macro_over_categories(cells)
                    summary["cells"].setdefault(feature, {}).setdefault(label, {}).setdefault(
                        condition, {}
                    )[metric] = {
                        "macro_mean": float(np.mean(per_seed)),
                        "macro_std_over_seeds": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                        "per_seed": per_seed,
                        "seeds": [int(s) for s in seeds],
                        "n_cells": len(cells),
                        "n_categories": len({c for c, _ in cells}),
                    }
        summary["coverage"][feature] = {
            "seeds": sorted({run["seed"] for run in runs if run["feature"] == feature}),
            "categories": sorted({run["category"] for run in runs if run["feature"] == feature}),
            "runs": sum(1 for run in runs if run["feature"] == feature),
        }

    # Paired tests: finalist vs baseline, paired over (category, seed).
    for feature in features:
        for metric in METRICS:
            raw_p: List[Tuple[str, float]] = []
            detail: Dict[str, Any] = {}
            for condition in conditions:
                final = table.get((feature, "final", condition, metric), {})
                base = table.get((feature, "base", condition, metric), {})
                paired = sorted(set(final) & set(base))
                if len(paired) < 6:
                    detail[condition] = {"n_pairs": len(paired), "p_value": None}
                    continue
                test = paired_wilcoxon([final[k] for k in paired], [base[k] for k in paired])
                detail[condition] = {
                    "n_pairs": len(paired),
                    "median_delta": float(
                        np.median([final[k] - base[k] for k in paired])
                    ),
                    **test,
                }
                raw_p.append((condition, float(test["p_value"])))
            adjusted = holm(raw_p) if raw_p else {}
            for condition, p_adj in adjusted.items():
                detail[condition]["p_holm"] = p_adj
                detail[condition]["significant"] = bool(p_adj < 0.05)
            summary["tests"].setdefault(feature, {})[metric] = detail

    # Cross-family tests (RQ2): deep vs classic under the same profile, paired
    # over (category, seed). This is the comparison the hypothesis is about.
    for metric in METRICS:
        for label in ("base", "final"):
            raw_p: List[Tuple[str, float]] = []
            detail: Dict[str, Any] = {}
            for condition in conditions:
                deep_cells = table.get(("deep", label, condition, metric), {})
                classic_cells = table.get(("classic", label, condition, metric), {})
                paired = sorted(set(deep_cells) & set(classic_cells))
                if len(paired) < 6:
                    detail[condition] = {"n_pairs": len(paired), "p_value": None}
                    continue
                test = paired_wilcoxon(
                    [deep_cells[k] for k in paired], [classic_cells[k] for k in paired]
                )
                detail[condition] = {
                    "n_pairs": len(paired),
                    "median_delta": float(
                        np.median([deep_cells[k] - classic_cells[k] for k in paired])
                    ),
                    **test,
                }
                raw_p.append((condition, float(test["p_value"])))
            adjusted = holm(raw_p) if raw_p else {}
            for condition, p_adj in adjusted.items():
                detail[condition]["p_holm"] = p_adj
                detail[condition]["significant"] = bool(p_adj < 0.05)
            summary["cross_family"].setdefault(label, {})[metric] = detail

    save_json(summary, args.output)
    print(f"[robustness] {len(runs)} runs -> {args.output}")
    for feature in features:
        cov = summary["coverage"][feature]
        print(f"  {feature}: {cov['runs']} runs, seeds={cov['seeds']}, cats={len(cov['categories'])}")

    if args.markdown:
        lines = ["| Condition | classic base | classic final | deep base | deep final |",
                 "|---|---|---|---|---|"]
        for condition in conditions:
            row = [condition]
            for feature in ("classic", "deep"):
                for label in ("base", "final"):
                    cell = summary["cells"].get(feature, {}).get(label, {}).get(condition, {}).get("auroc")
                    row.append(f"{cell['macro_mean']:.3f}" if cell else "–")
            lines.append("| " + " | ".join(row) + " |")
        Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[robustness] markdown -> {args.markdown}")


if __name__ == "__main__":
    main()
