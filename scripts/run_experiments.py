"""Config-driven experiment runner for MVTec AD one-class anomaly detection."""
import argparse
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.evaluate import evaluate_category
from src.experiment import (
    configure_determinism,
    load_config,
    save_json,
    set_seed,
    summarize,
)

TEXTURE_CATEGORIES = {"carpet", "grid", "leather", "tile", "wood"}
OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}

MODEL_COLORS = {
    "Classic (LBP+GLCM+HOG+Gabor+HSV)": "#E63946",
    "Classic (LBP+GLCM)": "#E63946",
    "WideResNet-50 (1536D)": "#1D3557",
    "WideResNet-50 (3072D)": "#1D3557",
    "WideResNet-50 + PCA (128D)": "#457B9D",
    "WideResNet-50 + PCA (64D)": "#2A9D8F",
}


def _model_color(name: str, index: int) -> str:
    if name in MODEL_COLORS:
        return MODEL_COLORS[name]
    return plt.cm.tab20(index % 20)


def plot_roc_curves(all_results: Dict[str, Any], output_path: str) -> None:
    """Plot ROC curves for every evaluated category in a grid."""
    categories = list(all_results.keys())
    num_categories = len(categories)
    ncols = min(5, num_categories)
    nrows = int(np.ceil(num_categories / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.0 * ncols, 4.2 * nrows),
        dpi=150,
        squeeze=False,
    )
    axes = axes.ravel()

    for ax, category in zip(axes, categories):
        models = all_results[category]["models"]
        for index, (model_name, data) in enumerate(models.items()):
            ax.plot(
                data["fpr"],
                data["tpr"],
                label=f"{model_name} (AUROC = {data['auroc']:.3f})",
                color=_model_color(model_name, index),
                linestyle="--" if "PCA" in model_name else "-",
                linewidth=1.8,
            )

        ax.plot([0, 1], [0, 1], "k:", alpha=0.5, label="Random (0.500)")
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("False Positive Rate (FPR)", fontsize=9)
        ax.set_ylabel("True Positive Rate (TPR)", fontsize=9)
        group = "Texture" if category in TEXTURE_CATEGORIES else "Object"
        ax.set_title(f"{category.capitalize()} ({group})", fontsize=11, fontweight="bold")
        ax.legend(loc="lower right", fontsize=7, framealpha=0.9)
        ax.grid(True, linestyle="--", alpha=0.5)

    for ax in axes[num_categories:]:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"\nROC curves plot saved to: {output_path}")


def print_summary_table(all_results: Dict[str, Any]) -> None:
    """Print a formatted per-category summary table."""
    print("\n" + "=" * 118)
    print("                              QUANTITATIVE RESULTS SUMMARY")
    print("=" * 118)
    header = (
        f"{'Category':<12} | {'Model':<28} | {'Dim':<5} | {'Mem(MB)':<8} | "
        f"{'AUROC':<7} | {'PixAUROC':<9} | {'AUPRO':<7} | {'F1':<6}"
    )
    print(header)
    print("-" * 118)

    for category, result in all_results.items():
        for model_name, metrics in result["models"].items():
            f1 = metrics.get("f1", {}).get("f1", float("nan"))
            pixel = metrics.get("pixel_auroc", float("nan"))
            pro = metrics.get("aupro", float("nan"))
            print(
                f"{category:<12} | {model_name:<28} | {metrics['dim']:<5} | "
                f"{metrics['memory_mb']:<8.1f} | {metrics['auroc']:<7.4f} | "
                f"{pixel:<9.4f} | {pro:<7.4f} | {f1:<6.4f}"
            )
        print("-" * 118)


def aggregate_results(all_results: Dict[str, Any]) -> Dict[str, Any]:
    """Aggregate metrics across categories, globally and by texture/object group."""
    model_names = sorted(
        {model for result in all_results.values() for model in result["models"]}
    )

    groups = {
        "texture": [c for c in all_results if c in TEXTURE_CATEGORIES],
        "object": [c for c in all_results if c not in TEXTURE_CATEGORIES],
    }

    def collect(categories: List[str], model: str, key: str) -> List[float]:
        values = []
        for category in categories:
            entry = all_results[category]["models"].get(model)
            if entry is not None:
                values.append(entry.get(key))
        return values

    summary: Dict[str, Any] = {"global": {}, "texture": {}, "object": {}}
    for model in model_names:
        summary["global"][model] = {
            "auroc": summarize(collect(list(all_results), model, "auroc")),
            "pixel_auroc": summarize(collect(list(all_results), model, "pixel_auroc")),
            "aupro": summarize(collect(list(all_results), model, "aupro")),
        }
        for group, categories in groups.items():
            if not categories:
                continue
            summary[group][model] = {
                "auroc": summarize(collect(categories, model, "auroc")),
                "pixel_auroc": summarize(collect(categories, model, "pixel_auroc")),
                "aupro": summarize(collect(categories, model, "aupro")),
            }
    return summary


def build_compact_report(all_results: Dict[str, Any]) -> Dict[str, Any]:
    """Compact, JSON-serializable per-category report."""
    report: Dict[str, Any] = {}
    for category, result in all_results.items():
        models: Dict[str, Any] = {}
        for model_name, entry in result["models"].items():
            models[model_name] = {
                "auroc": entry["auroc"],
                "dim": entry["dim"],
                "memory_mb": entry["memory_mb"],
                "extract_time": entry["extract_time"],
                "score_time": entry["score_time"],
                "f1": entry.get("f1"),
                "pixel_auroc": entry.get("pixel_auroc"),
                "aupro": entry.get("aupro"),
                "per_defect_auroc": entry.get("per_defect_auroc"),
            }
        report[category] = {
            "num_train": result.get("num_train"),
            "num_test": result.get("num_test"),
            "num_normal_test": result.get("num_normal_test"),
            "num_anomaly_test": result.get("num_anomaly_test"),
            "defect_types": result.get("defect_types"),
            "models": models,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MVTec AD anomaly detection experiments.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--categories", nargs="+", default=None)
    parser.add_argument("--pca-dims", nargs="+", type=int, default=None)
    parser.add_argument("--no-pixel", action="store_true", help="Skip pixel-level metrics.")
    parser.add_argument("--resize-size", type=int, default=None)
    parser.add_argument("--crop-size", type=int, default=None)
    parser.add_argument("--no-augment", action="store_true", help="Disable train-time augmentation.")
    parser.add_argument("--augment-profile", choices=["standard", "industrial", "none"], default=None)
    parser.add_argument("--augment-strength", type=float, default=None)
    parser.add_argument("--preprocess-steps", nargs="+", default=None,
                        help="Restoration chain, e.g. denoise clahe unsharp.")
    parser.add_argument("--scales", nargs="+", type=float, default=None,
                        help="Deep feature extraction scales, e.g. 1.0 1.5.")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.categories:
        config["categories"] = args.categories
    if args.pca_dims:
        config["pca_dims"] = args.pca_dims
    if args.no_pixel:
        config["compute_pixel_metrics"] = False
    if args.resize_size:
        config["resize_size"] = args.resize_size
    if args.crop_size:
        config["crop_size"] = args.crop_size
    if args.no_augment:
        config["augment"] = False
    if args.augment_profile:
        config["augment_profile"] = args.augment_profile
    if args.augment_strength is not None:
        config["augment_strength"] = args.augment_strength
    if args.preprocess_steps:
        config["preprocess_steps"] = args.preprocess_steps
    if args.scales:
        config["deep_scales"] = args.scales
    if args.output_dir:
        config["output_dir"] = args.output_dir

    set_seed(config.get("seed", 42))
    configure_determinism()

    output_dir = Path(config.get("output_dir", "./results"))
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using compute device: {device}")
    if device.type == "cuda":
        print(f"GPU device name: {torch.cuda.get_device_name(0)}")

    all_results: Dict[str, Any] = {}
    for category in config["categories"]:
        letterbox = bool(config.get("letterbox_objects", False)) and (category in OBJECT_CATEGORIES)
        all_results[category] = evaluate_category(
            dataset_root=config.get("dataset_root", "./MVTecAD"),
            category=category,
            device=device,
            pca_dims=config.get("pca_dims", [128, 64]),
            n_jobs=config.get("n_jobs", 8),
            compute_pixel_metrics=config.get("compute_pixel_metrics", True),
            aupro_fpr_limit=config.get("aupro_fpr_limit", 0.3),
            aupro_thresholds=config.get("aupro_thresholds", 50),
            seed=config.get("seed", 42),
            resize_size=config.get("resize_size", 256),
            crop_size=config.get("crop_size", 224),
            letterbox=letterbox,
            augment=config.get("augment", False),
            augment_profile=config.get("augment_profile", "standard"),
            augment_strength=config.get("augment_strength", 0.5),
            augmentation_policy=config.get("augmentation_policy", "global"),
            preprocess_steps=config.get("preprocess_steps", []),
            deep_scales=config.get("deep_scales", [1.0]),
            deep_layers=config.get("deep_layers", ["layer2", "layer3"]),
            classic_kwargs=config.get("classic", None),
        )

    print_summary_table(all_results)

    plot_path = output_dir / "mvtec_auroc_comparison.png"
    plot_roc_curves(all_results, str(plot_path))

    aggregated = aggregate_results(all_results)
    compact = build_compact_report(all_results)

    summary_payload = {
        "config": config,
        "global": aggregated["global"],
        "texture": aggregated["texture"],
        "object": aggregated["object"],
        "categories": compact,
    }

    detailed_payload = {
        "config": config,
        "aggregated": aggregated,
        "results": all_results,
    }

    summary_path = output_dir / "metrics_summary.json"
    detailed_path = output_dir / "metrics_detailed.json"
    save_json(summary_payload, str(summary_path))
    save_json(detailed_payload, str(detailed_path))

    print(f"\nSummary JSON saved to: {summary_path}")
    print(f"Detailed JSON saved to: {detailed_path}")


if __name__ == "__main__":
    main()
