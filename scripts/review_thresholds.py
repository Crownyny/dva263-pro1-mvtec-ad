"""Review the validation-percentile threshold calibration (Phase 2, P1-C).

Reads sweep runs that were produced with ``--threshold-percentiles`` (e.g.
``results/preprocessing/p1c_thresholds/``) and summarises, per percentile:

* operational F1, precision, recall and balanced accuracy (mean ± std over runs);
* the **observed false-positive rate on the test normals** next to the nominal
  rate ``(100 - p) / 100`` that a percentile ``p`` of the normal validation
  scores targets. A large gap means the validation normals do not represent the
  test normals well, so the percentile does not control false alarms as intended;
* per-category means, and paired per-category differences between percentiles.

Older runs do not store the FPR; it is recovered exactly from the stored values
as ``FPR = 1 - (2 * balanced_accuracy - recall)`` (balanced accuracy is the mean
of TPR and TNR, and recall is the TPR).

Writes ``threshold_review.json``, ``threshold_review.csv`` and
``threshold_review.png`` to ``--output-dir``.

Example::

    python -m scripts.review_thresholds \\
        --results-dir results/preprocessing/p1c_thresholds \\
        --output-dir results/preprocessing/p1c_thresholds/review
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.stats import paired_comparison


def _load(results_dir: Path) -> List[Dict[str, Any]]:
    runs = []
    for path in sorted(results_dir.rglob("*.json")):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if "result" in data and (data["result"].get("thresholds")):
            runs.append(data)
    return runs


def _fpr(entry: Dict[str, Any]) -> float:
    if entry.get("fpr_test_normals") is not None:
        return float(entry["fpr_test_normals"])
    recall = float(entry["f1_operational"]["recall"])
    return float(1.0 - (2.0 * float(entry["balanced_accuracy"]) - recall))


def _ms(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std()), "n": int(arr.size)}


def main() -> None:
    p = argparse.ArgumentParser(description="Review validation-percentile threshold calibration.")
    p.add_argument("--results-dir", default="./results/preprocessing/p1c_thresholds")
    p.add_argument("--output-dir", default=None, help="default: <results-dir>/review")
    p.add_argument("--config-hash", default=None,
                   help="only use runs of this config (hash or unique prefix); required if several configs are present")
    p.add_argument("--chosen", type=float, default=95.0, help="percentile currently chosen (for the paired tests)")
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.output_dir) if args.output_dir else results_dir / "review"
    runs = _load(results_dir)
    if not runs:
        raise SystemExit(f"No runs with per-percentile thresholds under {results_dir}")
    if args.config_hash:
        runs = [r for r in runs if r["config_hash"].startswith(args.config_hash)]
        if not runs:
            raise SystemExit(f"No runs for config {args.config_hash!r}")
    hashes = sorted({r["config_hash"] for r in runs})
    if len(hashes) > 1:
        raise SystemExit(f"Runs from several configs {hashes}; pass --config-hash to review one of them")

    per_pct: Dict[float, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    per_cat: Dict[float, Dict[str, Dict[str, List[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    oracle, n_val = [], defaultdict(set)
    for run in runs:
        res, cat = run["result"], run["category"]
        oracle.append(float(res["f1_oracle"]["f1"]))
        n_val[cat].add(int(res.get("num_val", -1)))
        for pct_key, entry in res["thresholds"].items():
            pct = float(pct_key)
            vals = {
                "f1": float(entry["f1_operational"]["f1"]),
                "precision": float(entry["f1_operational"]["precision"]),
                "recall": float(entry["f1_operational"]["recall"]),
                "balanced_accuracy": float(entry["balanced_accuracy"]),
                "fpr_test_normals": _fpr(entry),
            }
            for k, v in vals.items():
                per_pct[pct][k].append(v)
                per_cat[pct][cat][k].append(v)

    percentiles = sorted(per_pct)
    categories = sorted({r["category"] for r in runs})
    summary: Dict[str, Any] = {
        "source": str(results_dir),
        "n_runs": len(runs),
        "categories": categories,
        "seeds": sorted({int(r["seed"]) for r in runs}),
        "config_hashes": sorted({r["config_hash"] for r in runs}),
        "num_val_per_category": {c: sorted(v) for c, v in n_val.items()},
        "f1_oracle": _ms(oracle),
        "percentiles": {},
        "paired_vs_chosen": {},
    }
    for pct in percentiles:
        block = {k: _ms(v) for k, v in per_pct[pct].items()}
        block["nominal_fpr"] = round((100.0 - pct) / 100.0, 6)
        block["per_category"] = {
            c: {k: float(np.mean(v)) for k, v in per_cat[pct][c].items()} for c in categories
        }
        summary["percentiles"][str(pct)] = block

    chosen = float(args.chosen)
    if chosen in per_cat:
        for pct in percentiles:
            if pct == chosen:
                continue
            summary["paired_vs_chosen"][str(pct)] = {
                metric: paired_comparison(
                    {c: float(np.mean(per_cat[chosen][c][metric])) for c in categories},
                    {c: float(np.mean(per_cat[pct][c][metric])) for c in categories},
                )
                for metric in ("f1", "balanced_accuracy", "fpr_test_normals")
            }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "threshold_review.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / "threshold_review.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["percentile", "scope", "f1", "precision", "recall", "balanced_accuracy",
                         "fpr_test_normals", "nominal_fpr"])
        for pct in percentiles:
            blk = summary["percentiles"][str(pct)]
            writer.writerow([pct, "all", *(round(blk[k]["mean"], 4) for k in
                             ("f1", "precision", "recall", "balanced_accuracy", "fpr_test_normals")),
                             blk["nominal_fpr"]])
            for c in categories:
                pc = blk["per_category"][c]
                writer.writerow([pct, c, *(round(pc[k], 4) for k in
                                 ("f1", "precision", "recall", "balanced_accuracy", "fpr_test_normals")),
                                 blk["nominal_fpr"]])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        ax = axes[0]
        for metric, style in (("f1", "o-"), ("balanced_accuracy", "s-"), ("recall", "^--"), ("precision", "v--")):
            means = [summary["percentiles"][str(q)][metric]["mean"] for q in percentiles]
            stds = [summary["percentiles"][str(q)][metric]["std"] for q in percentiles]
            ax.errorbar(percentiles, means, yerr=stds, fmt=style, capsize=3, label=metric)
        ax.axhline(summary["f1_oracle"]["mean"], color="grey", ls=":", label="oracle F1 (optimistic)")
        ax.set_xlabel("validation percentile")
        ax.set_ylabel("test metric (mean ± std over runs)")
        ax.set_title("Operational metrics vs threshold percentile")
        ax.legend(fontsize=8)
        ax = axes[1]
        ax.plot(percentiles, [(100 - q) / 100 for q in percentiles], "k--", label="nominal FPR")
        for c in categories:
            ax.plot(percentiles, [summary["percentiles"][str(q)]["per_category"][c]["fpr_test_normals"]
                                  for q in percentiles], "o-", label=c)
        ax.set_xlabel("validation percentile")
        ax.set_ylabel("FPR on test normals")
        ax.set_title("Nominal vs observed false-positive rate")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / "threshold_review.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # plotting is optional
        print(f"[review] plot skipped: {exc}")

    print(f"[review] {len(runs)} runs, percentiles {percentiles}, oracle F1 {summary['f1_oracle']['mean']:.4f}")
    print("  pct   F1      BA      recall  FPR_obs  FPR_nominal")
    for pct in percentiles:
        b = summary["percentiles"][str(pct)]
        print(f"  {pct:<5} {b['f1']['mean']:.4f}  {b['balanced_accuracy']['mean']:.4f}  {b['recall']['mean']:.4f}  "
              f"{b['fpr_test_normals']['mean']:.4f}   {b['nominal_fpr']:.2f}")
    print(f"[review] -> {out_dir}")


if __name__ == "__main__":
    main()
