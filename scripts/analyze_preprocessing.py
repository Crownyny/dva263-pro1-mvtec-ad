"""Aggregate preprocessing-sweep results into mean/std tables and paired tests.

Reads the per-run JSONs written by ``scripts.run_preprocessing_sweep`` and writes
``summary.json`` + ``summary.csv`` (one row per config_hash), plus per-category
means. Keeps all runs (no cherry-picking).

Extra modes (Phase 2 plan §6 and §8):

``--select``
    Apply the pre-registered dev selection rule: maximise the macro-mean AUPRO
    subject to the image AUROC being within one std of the best AUROC.

``--compare BASELINE CANDIDATE``
    Paired comparison over categories (mean over seeds per category):
    mean/median difference, bootstrap 95% CI, wins/losses, paired Wilcoxon
    p-values with Holm correction across the compared metrics, and the
    texture/object split. With ``--margin`` the non-inferiority decision for
    the held-out confirmation (gate G2) is printed as well.

Config hashes can be abbreviated to any unique prefix.

Examples::

    python -m scripts.analyze_preprocessing --results-dir results/preprocessing/p1b_dev_confirm \\
        --output results/preprocessing/p1b_dev_confirm/summary --select

    python -m scripts.analyze_preprocessing --results-dir results/preprocessing/p2_heldout \\
        --output results/preprocessing/p2_heldout/summary \\
        --compare ab522f3d8d10 b233ac23563a --margin 0.01
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from src.stats import holm_adjust, paired_comparison

TEXTURE_CATEGORIES = {"carpet", "grid", "leather", "tile", "wood"}

METRICS: Dict[str, Callable[[Dict[str, Any]], Optional[float]]] = {
    "auroc": lambda r: r.get("auroc"),
    "pixel_auroc": lambda r: r.get("pixel_auroc"),
    "aupro": lambda r: r.get("aupro"),
    "f1_operational": lambda r: (r.get("f1_operational") or {}).get("f1"),
    "f1_oracle": lambda r: (r.get("f1_oracle") or {}).get("f1"),
    "balanced_accuracy": lambda r: r.get("balanced_accuracy"),
    "fpr_test_normals": lambda r: r.get("fpr_test_normals"),
    "memory_mb": lambda r: r.get("memory_mb"),
}
# Metrics compared by default in --compare (threshold-free primaries first).
COMPARE_METRICS = ["auroc", "aupro", "pixel_auroc", "f1_operational", "balanced_accuracy"]


def _load_runs(results_dir: Path) -> List[Dict[str, Any]]:
    runs = []
    for path in sorted(results_dir.rglob("*.json")):
        if path.name.startswith("summary"):
            continue
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if "result" in data and "config_hash" in data:
            runs.append(data)
    return runs


def _finite(value: Any) -> bool:
    return value is not None and isinstance(value, (int, float)) and np.isfinite(value)


def per_category_means(group: List[Dict[str, Any]], metric: str) -> Dict[str, float]:
    """Mean over seeds per category for one config."""
    getter = METRICS[metric]
    by_cat: Dict[str, List[float]] = defaultdict(list)
    for run in group:
        value = getter(run["result"])
        if _finite(value):
            by_cat[run["category"]].append(float(value))
    return {cat: float(np.mean(vals)) for cat, vals in by_cat.items()}


def _resolve(prefix: str, keys: List[str]) -> str:
    matches = [k for k in keys if k.startswith(prefix)]
    if len(matches) != 1:
        raise SystemExit(f"Config hash prefix {prefix!r} matches {len(matches)} configs: {matches}")
    return matches[0]


def _label(study: Dict[str, Any]) -> str:
    steps = "+".join(study.get("restoration") or []) or "-"
    return (f"{study.get('feature')}/{study.get('augment_profile')}/{study.get('augmentation_policy')}"
            f"/res{study.get('crop_size')}/rest:{steps}")


def summarize_groups(groups: Dict[str, List[Dict[str, Any]]], studies: Dict[str, Dict[str, Any]],
                     sort_by: str) -> tuple:
    rows, detail = [], {}
    for key, group in groups.items():
        study = studies[key]
        row: Dict[str, Any] = {"config_hash": key, "n_runs": len(group)}
        for label in ("feature", "reducer", "detector", "resize_size", "crop_size",
                      "augment_profile", "augmentation_policy"):
            row[label] = study.get(label)
        row["n_categories"] = len({r["category"] for r in group})
        cat_detail: Dict[str, Dict[str, float]] = {}
        for metric, getter in METRICS.items():
            values = [float(getter(r["result"])) for r in group if _finite(getter(r["result"]))]
            row[f"{metric}_mean"] = float(np.mean(values)) if values else float("nan")
            row[f"{metric}_std"] = float(np.std(values)) if values else float("nan")
            row[f"{metric}_n"] = len(values)
            cats = per_category_means(group, metric)
            row[f"{metric}_macro"] = float(np.mean(list(cats.values()))) if cats else float("nan")
            for cat, value in cats.items():
                cat_detail.setdefault(cat, {})[metric] = value
        detail[key] = {
            "study": study,
            # kept for backward compatibility: per-category mean of the sort metric
            "per_category": {c: {"mean": m[sort_by], "n": sum(1 for r in group if r["category"] == c)}
                             for c, m in cat_detail.items() if sort_by in m},
            "per_category_all": cat_detail,
        }
        rows.append(row)
    rows.sort(key=lambda r: (not np.isfinite(r[f"{sort_by}_mean"]), -np.nan_to_num(r[f"{sort_by}_mean"], nan=-1e9)))
    return rows, detail


def summarize_corrupted(groups: Dict[str, List[Dict[str, Any]]], studies: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Clean vs corrupted table: macro mean (over categories) per config x corruption@severity."""
    rows = []
    for key, group in groups.items():
        keys = sorted({k for r in group for k in (r["result"].get("corrupted") or {})})
        if not keys:
            continue
        variants = [("clean", lambda r: r["result"])] + [
            (k, (lambda kk: (lambda r: (r["result"].get("corrupted") or {}).get(kk) or {}))(k)) for k in keys
        ]
        for name, get_entry in variants:
            row: Dict[str, Any] = {"config_hash": key, "label": _label(studies[key]), "condition": name}
            for metric in ("auroc", "aupro", "pixel_auroc", "fpr_test_normals"):
                by_cat: Dict[str, List[float]] = defaultdict(list)
                for run in group:
                    value = get_entry(run).get(metric)
                    if _finite(value):
                        by_cat[run["category"]].append(float(value))
                cat_means = [float(np.mean(v)) for v in by_cat.values()]
                row[f"{metric}_macro"] = float(np.mean(cat_means)) if cat_means else float("nan")
                row[f"{metric}_n_categories"] = len(cat_means)
            rows.append(row)
    return rows


def select_config(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pre-registered dev rule (plan §8): max macro AUPRO s.t. AUROC within 1 std of the best.

    The tolerance is the across-run std of the AUROC-best config. Memory/time
    budget is reported but not enforced here (all compared configs share the
    detector and feature size). Ties are left for the parsimony tie-break.
    """
    valid = [r for r in rows if np.isfinite(r["auroc_macro"]) and np.isfinite(r["aupro_macro"])]
    if not valid:
        return {"selected": None, "reason": "no config has both AUROC and AUPRO"}
    best_auroc = max(valid, key=lambda r: r["auroc_macro"])
    tol = float(best_auroc["auroc_std"])
    eligible = [r for r in valid if r["auroc_macro"] >= best_auroc["auroc_macro"] - tol]
    chosen = max(eligible, key=lambda r: r["aupro_macro"])
    return {
        "selected": chosen["config_hash"],
        "best_auroc_config": best_auroc["config_hash"],
        "auroc_tolerance": tol,
        "eligible": [r["config_hash"] for r in eligible],
        "selected_auroc_macro": chosen["auroc_macro"],
        "selected_aupro_macro": chosen["aupro_macro"],
    }


def compare_configs(groups: Dict[str, List[Dict[str, Any]]], base: str, cand: str,
                    metrics: List[str], margin: Optional[float], n_boot: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {"baseline": base, "candidate": cand, "metrics": {}, "groups": {}}
    for metric in metrics:
        a = per_category_means(groups[base], metric)
        b = per_category_means(groups[cand], metric)
        out["metrics"][metric] = paired_comparison(a, b, n_boot=n_boot)
        for name, members in (("texture", TEXTURE_CATEGORIES), ("object", None)):
            sel = (lambda c: c in TEXTURE_CATEGORIES) if members else (lambda c: c not in TEXTURE_CATEGORIES)
            sub = paired_comparison({c: v for c, v in a.items() if sel(c)},
                                    {c: v for c, v in b.items() if sel(c)}, n_boot=n_boot)
            out["groups"].setdefault(name, {})[metric] = {
                k: sub.get(k) for k in ("n_categories", "baseline_mean", "candidate_mean", "mean_diff", "wins", "losses")
            }
    raw = [out["metrics"][m].get("wilcoxon_p", float("nan")) for m in metrics]
    for m, adj in zip(metrics, holm_adjust(raw)):
        out["metrics"][m]["wilcoxon_p_holm"] = adj
    if margin is not None:
        decision = {}
        for m in ("auroc", "aupro"):
            res = out["metrics"].get(m) or {}
            low = (res.get("ci95") or {}).get("low", float("nan"))
            decision[m] = {"ci95_low": low, "non_inferior": bool(np.isfinite(low) and low > -margin)}
        out["g2_decision"] = {
            "rule": f"candidate non-inferior to baseline on held-out: lower 95% bootstrap CI of "
                    f"(candidate - baseline) > -{margin} for both image AUROC and AUPRO",
            "margin": margin,
            "per_metric": decision,
            "confirmed": all(d["non_inferior"] for d in decision.values()),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate preprocessing sweep results.")
    p.add_argument("--results-dir", default="./results/preprocessing")
    p.add_argument("--output", default="./results/preprocessing/summary")
    p.add_argument("--sort-by", choices=sorted(METRICS), default="auroc")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--select", action="store_true", help="apply the pre-registered dev selection rule")
    p.add_argument("--compare", nargs=2, metavar=("BASELINE", "CANDIDATE"), default=None)
    p.add_argument("--compare-metrics", nargs="*", default=COMPARE_METRICS, choices=sorted(METRICS))
    p.add_argument("--margin", type=float, default=None,
                   help="non-inferiority margin for the G2 decision (e.g. 0.01)")
    p.add_argument("--n-boot", type=int, default=10000)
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

    rows, detail = summarize_groups(groups, studies, args.sort_by)
    payload: Dict[str, Any] = {"rows": rows, "detail": detail}

    if args.select:
        payload["selection"] = select_config(rows)
    corrupted_rows = summarize_corrupted(groups, studies)
    if corrupted_rows:
        payload["corrupted"] = corrupted_rows

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.compare:
        base = _resolve(args.compare[0], list(groups))
        cand = _resolve(args.compare[1], list(groups))
        comparison = compare_configs(groups, base, cand, args.compare_metrics, args.margin, args.n_boot)
        comparison["baseline_label"] = _label(studies[base])
        comparison["candidate_label"] = _label(studies[cand])
        cmp_path = output.parent / f"{output.name}_compare_{base[:8]}_vs_{cand[:8]}.json"
        cmp_path.write_text(json.dumps(comparison, indent=2))
        payload["comparisons"] = [str(cmp_path.name)]

    output.with_suffix(".json").write_text(json.dumps(payload, indent=2))
    fieldnames = list(rows[0].keys())
    with open(output.with_suffix(".csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if corrupted_rows:
        with open(output.parent / f"{output.name}_corrupted.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(corrupted_rows[0].keys()))
            writer.writeheader()
            writer.writerows(corrupted_rows)

    print(f"[analyze] {len(rows)} configs, {len(runs)} runs -> {output.with_suffix('.json')} / .csv")
    print(f"[analyze] top by {args.sort_by} (mean over runs; macro = mean of per-category means):")
    for row in rows[: args.top]:
        print(f"  {row['config_hash']}  {args.sort_by}={row[f'{args.sort_by}_mean']:.4f}"
              f"±{row[f'{args.sort_by}_std']:.4f} macro={row[f'{args.sort_by}_macro']:.4f}  "
              f"n={row['n_runs']}  {_label(studies[row['config_hash']])}")

    if corrupted_rows:
        print("[analyze] clean vs corrupted (macro over categories): config  condition  AUROC  AUPRO")
        for r in corrupted_rows:
            print(f"  {r['config_hash'][:8]}  {r['condition']:<22} {r['auroc_macro']:.4f}  {r['aupro_macro']:.4f}")

    if args.select:
        sel = payload["selection"]
        print(f"[select] rule: max macro AUPRO s.t. macro AUROC >= best - {sel.get('auroc_tolerance', float('nan')):.4f}")
        print(f"[select] eligible={sel.get('eligible')} -> selected={sel.get('selected')}")

    if args.compare:
        print(f"[compare] baseline {base} ({comparison['baseline_label']})")
        print(f"[compare] candidate {cand} ({comparison['candidate_label']})")
        print("  metric              n  base    cand    diff     95% CI              W/L   p      p_holm")
        for m in args.compare_metrics:
            r = comparison["metrics"][m]
            if not r.get("n_categories"):
                print(f"  {m:<18} no shared categories")
                continue
            ci = r["ci95"]
            print(f"  {m:<18} {r['n_categories']:>2}  {r['baseline_mean']:.4f}  {r['candidate_mean']:.4f}  "
                  f"{r['mean_diff']:+.4f}  [{ci['low']:+.4f}, {ci['high']:+.4f}]  "
                  f"{r['wins']}/{r['losses']}  {r['wilcoxon_p']:.3f}  {r['wilcoxon_p_holm']:.3f}")
        if "g2_decision" in comparison:
            g2 = comparison["g2_decision"]
            print(f"[G2] {g2['rule']}")
            print(f"[G2] confirmed = {g2['confirmed']}  {g2['per_metric']}")
        print(f"[compare] -> {cmp_path}")


if __name__ == "__main__":
    main()
