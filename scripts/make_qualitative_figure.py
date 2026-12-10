"""Qualitative figure: defective input, ground truth and predicted anomaly map.

Builds the finalist pipeline for a few categories (deep features where the
detector is strongest, classical descriptors on the two hardest object
categories), picks the first anomalous test image per category, and renders one
row per category with the input (ground-truth contour), the mask and the
predicted score map. The per-category panels are cached under
``results/qualitative/panels`` so an interrupted run resumes where it stopped.

Example:
    python -m scripts.make_qualitative_figure --output results/eda/figures/fig_qualitative.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


from src.dataset import MVTecDataset
from src.experiment import configure_determinism, load_config, set_seed
from src.metrics import upsample_score_map
from src.pipeline import build_pipeline

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}

# category -> feature family used for the panel (deep where it is strongest,
# classical on the two hardest object categories to show failure modes).
PANELS: List[Tuple[str, str]] = [
    ("carpet", "deep"),
    ("bottle", "deep"),
    ("screw", "classic"),
    ("metal_nut", "classic"),
]


def _grid(num_patches: int) -> Tuple[int, int]:
    side = int(round(np.sqrt(num_patches)))
    if side * side != num_patches:
        raise ValueError("patch scores are not a square grid")
    return side, side


def _dataset(config: Dict[str, Any], category: str, split: str, seed: int) -> MVTecDataset:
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


def _panel(config: Dict[str, Any], category: str, family: str, seed: int, n_jobs: int, out: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crop = int(config.get("crop_size", 224))
    feature_kwargs = (
        dict(config.get("classic", {})) if family == "classic"
        else {"device": device, "layers": tuple(config.get("deep_layers", ("layer2", "layer3"))),
              "scales": tuple(config.get("deep_scales", (1.0,)))}
    )
    train_ds = _dataset(config, category, "train", seed)
    test_ds = _dataset(config, category, "test", seed)

    pipe = build_pipeline({
        "feature": family, "feature_kwargs": feature_kwargs,
        "reducer": "standardize", "detector": "knn",
    })
    pipe.fit([train_ds[i] for i in range(len(train_ds))], n_jobs=n_jobs)

    # First anomalous image of the category (deterministic order).
    idx = next(i for i in range(len(test_ds)) if int(test_ds.samples[i]["label"]) == 1)
    sample = test_ds[idx]
    _, patch_scores = pipe.score(sample)
    score_map = upsample_score_map(np.asarray(patch_scores, np.float32), _grid(len(patch_scores)), (crop, crop))
    mask = np.asarray(test_ds.get_mask(idx), dtype=np.float32)
    image = np.asarray(sample["classic_rgb"], dtype=np.float32) / 255.0

    np.savez_compressed(out, image=image, mask=mask, score=score_map,
                        category=np.array(category), family=np.array(family))
    print(f"[qualitative] {category} ({family}): score range "
          f"{float(score_map.min()):.2f}-{float(score_map.max()):.2f} -> {out.name}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Qualitative anomaly-map figure.")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-jobs", type=int, default=8)
    p.add_argument("--panel-dir", default="./results/qualitative/panels")
    p.add_argument("--output", default="./results/eda/figures/fig_qualitative.png")
    p.add_argument("--dpi", type=int, default=220)
    args = p.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)
    configure_determinism()
    panel_dir = Path(args.panel_dir)
    panel_dir.mkdir(parents=True, exist_ok=True)

    panels = []
    for category, family in PANELS:
        path = panel_dir / f"{category}_{family}.npz"
        if not path.exists():
            _panel(config, category, family, args.seed, args.n_jobs, path)
        data = np.load(path, allow_pickle=True)
        panels.append((str(data["category"]), str(data["family"]), data["image"], data["mask"], data["score"]))

    # Two columns (input with contour, prediction) and one row per category.
    fig, axes = plt.subplots(len(panels), 2, figsize=(3.6, 1.05 * len(panels) + 0.35), dpi=args.dpi)
    for row, (category, family, image, mask, score) in enumerate(panels):
        ax_in, ax_map = axes[row]
        ax_in.imshow(np.clip(image, 0, 1))
        if mask.max() > 0:
            ax_in.contour(mask > 0.5, levels=[0.5], colors="#ff7a18", linewidths=0.8)
        ax_in.set_ylabel(f"{category.replace('_', ' ')}\n({family})", fontsize=6.0, linespacing=1.1)
        ax_in.set_xticks([]); ax_in.set_yticks([])
        if row == 0:
            ax_in.set_title("input + GT", fontsize=6.5, pad=3)

        ax_map.imshow(np.clip(image, 0, 1), cmap="gray")
        span = float(score.max() - score.min()) or 1.0
        norm_score = (score - float(score.min())) / span
        im = ax_map.imshow(norm_score, cmap="jet", alpha=0.55, vmin=0.0, vmax=1.0)
        if mask.max() > 0:
            ax_map.contour(mask > 0.5, levels=[0.5], colors="white", linewidths=0.7, linestyles="--")
        ax_map.set_xticks([]); ax_map.set_yticks([])
        if row == 0:
            ax_map.set_title("prediction", fontsize=6.5, pad=3)

    fig.subplots_adjust(left=0.13, right=0.93, top=1 - 0.2 / (1.05 * len(panels) + 0.35),
                        bottom=0.02, wspace=0.05, hspace=0.12)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.02)
    cbar.ax.tick_params(labelsize=5)
    cbar.set_label("normalised score", fontsize=5.5)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    print(f"[qualitative] wrote {out}")


if __name__ == "__main__":
    main()
