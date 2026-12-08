"""Exploratory data analysis of MVTec AD (Phase 1, issue #2).

Characterises the dataset and writes the figures/tables the report needs. Only
the raw dataset is read; nothing here is fitted on test labels for model
selection (test labels/masks are used *descriptively*: counts, defect sizes and
colouring of projections).

Outputs (``--output-dir``, default ``results/eda``):

    eda_summary.json          everything below, machine-readable
    eda_summary.md            report-ready tables (generated, do not edit by hand)
    counts.csv                per category: train/test normal/anomalous, defect types
    defect_types.csv          per category x defect type: #images, mask area stats
    defect_sizes.csv          one row per anomalous test image: area fraction, #regions
    size_bins.json            global tercile edges of defect area -> small/medium/large
                              (reused by the error analysis by defect size, Phase 7)
    resolution.csv            native image sizes / modes per category
    characterization.csv      texture-vs-object image statistics on train normals
    projection_stats.json     patch-feature separability per category
    figures/fig_*.png         counts, defect types, defect sizes, characterization,
                              examples with masks, PCA / t-SNE projections

Feature projections (also support professor recommendation R4):
    patch features of the configured extractor (classic 112-D by default, or
    ``--feature deep``) are standardised and projected with a PCA that is
    **fitted on normal training patches only**; normal test patches and
    defective test patches (>= ``--defect-fraction`` of the patch inside the
    mask) are then projected. t-SNE is unsupervised; labels only colour points.
    A patch-level 1-NN AUROC to the normal-train bank is reported as a
    descriptive separability measure (not used to select anything).

Examples::

    python -m scripts.run_eda                                  # all 15 categories, classic projections
    python -m scripts.run_eda --categories carpet bottle --projection-categories carpet bottle
    python -m scripts.run_eda --feature deep --projection-categories carpet bottle metal_nut
    python -m scripts.run_eda --no-projections                 # statistics and figures only (fast)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

from src.experiment import load_config

TEXTURE_CATEGORIES = ["carpet", "grid", "leather", "tile", "wood"]
OBJECT_CATEGORIES = [
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
]

# Validated categorical slots (light surface): texture, object, third series.
COLOR_TEXTURE = "#257de0"
COLOR_OBJECT = "#f47230"
COLOR_THIRD = "#00b894"
INK = "#191919"
INK_2 = "#666666"


def group_of(category: str) -> str:
    return "texture" if category in TEXTURE_CATEGORIES else "object"


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------
def list_category(root: Path, category: str) -> Dict[str, Any]:
    """Inventory of one category: image paths per split/defect type and mask paths."""
    cat_dir = root / category
    if not cat_dir.exists():
        raise FileNotFoundError(f"Category folder not found: {cat_dir}")
    inv: Dict[str, Any] = {"train": defaultdict(list), "test": defaultdict(list), "masks": {}}
    for split in ("train", "test"):
        split_dir = cat_dir / split
        if not split_dir.exists():
            continue
        for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            inv[split][defect_dir.name] = sorted(defect_dir.glob("*.png"))
    for defect, paths in inv["test"].items():
        if defect == "good":
            continue
        for path in paths:
            mask = cat_dir / "ground_truth" / defect / f"{path.stem}_mask.png"
            inv["masks"][str(path)] = mask if mask.exists() else None
    return inv


def count_rows(category: str, inv: Dict[str, Any]) -> Dict[str, Any]:
    test = inv["test"]
    defect_types = {d: len(p) for d, p in test.items() if d != "good"}
    return {
        "category": category,
        "group": group_of(category),
        "train_normal": len(inv["train"].get("good", [])),
        "test_normal": len(test.get("good", [])),
        "test_anomalous": int(sum(defect_types.values())),
        "n_defect_types": len(defect_types),
        "masks_missing": int(sum(1 for m in inv["masks"].values() if m is None)),
        "defect_types": defect_types,
    }


def image_header(path: Path) -> tuple:
    with Image.open(path) as img:
        return img.size, img.mode


def resolution_rows(category: str, inv: Dict[str, Any]) -> Dict[str, Any]:
    sizes: Counter = Counter()
    modes: Counter = Counter()
    for split in ("train", "test"):
        for paths in inv[split].values():
            for path in paths:
                size, mode = image_header(path)
                sizes[f"{size[0]}x{size[1]}"] += 1
                modes[mode] += 1
    return {
        "category": category,
        "group": group_of(category),
        "sizes": dict(sizes),
        "modes": dict(modes),
        "n_images": int(sum(sizes.values())),
    }


def defect_size_rows(category: str, inv: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for defect, paths in inv["test"].items():
        if defect == "good":
            continue
        for path in paths:
            mask_path = inv["masks"].get(str(path))
            if mask_path is None:
                continue
            mask = np.asarray(Image.open(mask_path).convert("L")) > 127
            _, n_regions = ndimage.label(mask)
            rows.append({
                "category": category,
                "group": group_of(category),
                "defect_type": defect,
                "image": f"{defect}/{path.name}",
                "mask_h": int(mask.shape[0]),
                "mask_w": int(mask.shape[1]),
                "area_fraction": float(mask.mean()),
                "n_regions": int(n_regions),
            })
    return rows


def size_bins(area_fractions: Sequence[float]) -> Dict[str, Any]:
    """Global tercile edges -> small / medium / large."""
    arr = np.asarray(list(area_fractions), dtype=np.float64)
    if arr.size == 0:
        return {"edges": [], "labels": ["small", "medium", "large"], "counts": {}}
    q1, q2 = np.percentile(arr, [100 / 3, 200 / 3])
    labels = np.where(arr <= q1, "small", np.where(arr <= q2, "medium", "large"))
    return {
        "method": "global terciles of mask area fraction over all anomalous test images",
        "edges": [float(q1), float(q2)],
        "labels": ["small", "medium", "large"],
        "rule": "small: area <= edges[0]; medium: edges[0] < area <= edges[1]; large: area > edges[1]",
        "counts": {k: int((labels == k).sum()) for k in ("small", "medium", "large")},
    }


def assign_bin(area: float, edges: Sequence[float]) -> str:
    if not edges:
        return "n/a"
    return "small" if area <= edges[0] else ("medium" if area <= edges[1] else "large")


# ---------------------------------------------------------------------------
# Texture vs object characterisation (train normals only)
# ---------------------------------------------------------------------------
def colorfulness(rgb: np.ndarray) -> float:
    """Hasler & Suesstrunk (2003) colourfulness metric."""
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    rg, yb = r - g, 0.5 * (r + g) - b
    return float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))


def gray_entropy(gray: np.ndarray) -> float:
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def edge_density(gray: np.ndarray, threshold: float = 0.1) -> float:
    g = gray.astype(np.float64) / 255.0
    mag = np.hypot(ndimage.sobel(g, axis=0), ndimage.sobel(g, axis=1))
    return float((mag > threshold * mag.max() if mag.max() > 0 else mag > 1).mean())


def stationarity_cv(gray: np.ndarray, blocks: int = 4) -> float:
    """Coefficient of variation of block means (low = spatially stationary, texture-like)."""
    h, w = gray.shape
    bh, bw = h // blocks, w // blocks
    means = [gray[i * bh:(i + 1) * bh, j * bw:(j + 1) * bw].mean()
             for i in range(blocks) for j in range(blocks)]
    means = np.asarray(means, dtype=np.float64)
    return float(means.std() / (means.mean() + 1e-6))


def characterize(category: str, paths: Sequence[Path], max_images: int, size: int = 256) -> Dict[str, Any]:
    paths = list(paths)[:max_images]
    stats: Dict[str, List[float]] = defaultdict(list)
    stack = []
    for path in paths:
        rgb = np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR))
        gray = np.asarray(Image.fromarray(rgb).convert("L"))
        stats["intensity_mean"].append(float(gray.mean()))
        stats["intensity_std"].append(float(gray.std()))
        stats["colorfulness"].append(colorfulness(rgb))
        stats["entropy_bits"].append(gray_entropy(gray))
        stats["edge_density"].append(edge_density(gray))
        stats["stationarity_cv"].append(stationarity_cv(gray))
        stack.append(np.asarray(Image.fromarray(gray).resize((64, 64), Image.BILINEAR), dtype=np.float64))
    row: Dict[str, Any] = {"category": category, "group": group_of(category), "n_images": len(paths)}
    for key, values in stats.items():
        row[key] = float(np.mean(values))
    if stack:
        arr = np.stack(stack)
        # Structure that survives averaging: high for aligned objects, ~0 for textures.
        row["mean_image_structure"] = float(arr.mean(axis=0).std() / (arr.std(axis=(1, 2)).mean() + 1e-6))
    return row


# ---------------------------------------------------------------------------
# Patch-feature projections
# ---------------------------------------------------------------------------
def window_mask_fraction(mask: np.ndarray, window: int, stride: int) -> np.ndarray:
    """Fraction of each classic sliding window that lies inside the mask (row-major)."""
    h, w = mask.shape
    integral = np.pad(mask.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    out = []
    for y in range(0, h - window + 1, stride):
        for x in range(0, w - window + 1, stride):
            s = integral[y + window, x + window] - integral[y, x + window] - integral[y + window, x] + integral[y, x]
            out.append(s / float(window * window))
    return np.asarray(out, dtype=np.float64)


def grid_mask_fraction(mask: np.ndarray, side: int) -> np.ndarray:
    """Fraction of each cell of a ``side x side`` grid inside the mask (deep feature grid)."""
    img = Image.fromarray((mask * 255).astype(np.uint8)).resize((side, side), Image.BOX)
    return (np.asarray(img, dtype=np.float64) / 255.0).ravel()


def _patch_auroc(normal_d: np.ndarray, defect_d: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if normal_d.size == 0 or defect_d.size == 0:
        return float("nan")
    y = np.r_[np.zeros(normal_d.size), np.ones(defect_d.size)]
    return float(roc_auc_score(y, np.r_[normal_d, defect_d]))


def project_category(root: Path, category: str, config: Dict[str, Any], feature: str,
                     defect_fraction: float, max_train: int, max_points: int, seed: int,
                     fig_dir: Optional[Path]) -> Dict[str, Any]:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    from src.dataset import MVTecDataset

    resize = int(config.get("resize_size", 256))
    crop = int(config.get("crop_size", 224))
    letterbox = bool(config.get("letterbox_objects", True)) and category in OBJECT_CATEGORIES
    common = dict(resize_size=resize, crop_size=crop, letterbox=letterbox, augment=False, seed=seed)
    train_ds = MVTecDataset(str(root), category, split="train", **common)
    test_ds = MVTecDataset(str(root), category, split="test", **common)

    rng = np.random.RandomState(seed)
    train_idx = rng.permutation(len(train_ds))[:max_train]

    if feature == "classic":
        from src.classic_features import extract_classic_patch_descriptors

        ckw = dict(config.get("classic", {}))
        window, stride = int(ckw.get("window_size", 28)), int(ckw.get("stride", 14))

        def feats(sample):
            return extract_classic_patch_descriptors(sample["classic_gray"], rgb_img=sample["classic_rgb"], **ckw)

        def frac(mask):
            return window_mask_fraction(mask, window, stride)
    else:
        import torch

        from src.deep_features import DeepFeatureExtractor

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extractor = DeepFeatureExtractor(device, layers=tuple(config.get("deep_layers", ("layer2", "layer3"))),
                                         scales=tuple(config.get("deep_scales", (1.0,))))

        def feats(sample):
            with torch.no_grad():
                return extractor(sample["deep_tensor"].unsqueeze(0))[0].cpu().numpy()

        def frac(mask):  # deep patches form a square grid over the crop
            return None  # computed in the loop from the number of patches

    train_feats = np.concatenate([feats(train_ds[int(i)]) for i in train_idx], axis=0)
    scaler = StandardScaler().fit(train_feats)
    train_z = scaler.transform(train_feats)
    pca = PCA(n_components=2, random_state=seed).fit(train_z)

    normal_list, defect_list, defect_types = [], [], []
    for i in range(len(test_ds)):
        sample = test_ds[i]
        f = scaler.transform(feats(sample))
        if int(sample["label"]) == 0:
            normal_list.append(f)
            continue
        mask = test_ds.get_mask(i)
        fr = frac(mask) if feature == "classic" else grid_mask_fraction(mask, int(round(np.sqrt(len(f)))))
        sel = fr >= defect_fraction
        if sel.any():
            defect_list.append(f[sel])
            defect_types.extend([sample["defect_type"]] * int(sel.sum()))
    normal_z = np.concatenate(normal_list) if normal_list else np.zeros((0, train_z.shape[1]))
    defect_z = np.concatenate(defect_list) if defect_list else np.zeros((0, train_z.shape[1]))

    nn = NearestNeighbors(n_neighbors=1).fit(train_z)
    d_norm = nn.kneighbors(normal_z)[0].ravel() if len(normal_z) else np.zeros(0)
    d_def = nn.kneighbors(defect_z)[0].ravel() if len(defect_z) else np.zeros(0)

    def sub(arr, k):
        if len(arr) <= k:
            return np.arange(len(arr))
        return np.sort(rng.choice(len(arr), size=k, replace=False))

    i_tr, i_no, i_de = sub(train_z, max_points), sub(normal_z, max_points), sub(defect_z, max_points)
    p_tr, p_no = pca.transform(train_z[i_tr]), pca.transform(normal_z[i_no]) if len(i_no) else np.zeros((0, 2))
    p_de = pca.transform(defect_z[i_de]) if len(i_de) else np.zeros((0, 2))

    tsne_xy = None
    joint = np.concatenate([normal_z[i_no], defect_z[i_de]]) if len(i_de) else normal_z[i_no]
    if len(joint) >= 10:
        perplexity = float(min(30, max(5, (len(joint) - 1) // 3)))
        tsne_xy = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(joint)

    result = {
        "category": category,
        "group": group_of(category),
        "feature": feature,
        "feature_dim": int(train_z.shape[1]),
        "n_train_images": int(len(train_idx)),
        "n_train_patches": int(len(train_z)),
        "n_test_normal_patches": int(len(normal_z)),
        "n_defect_patches": int(len(defect_z)),
        "defect_fraction_threshold": defect_fraction,
        "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "patch_1nn_auroc": _patch_auroc(d_norm, d_def),
        "median_1nn_distance": {"test_normal": float(np.median(d_norm)) if d_norm.size else float("nan"),
                                "defective": float(np.median(d_def)) if d_def.size else float("nan")},
        "defect_patches_per_type": dict(Counter(defect_types)),
    }

    if fig_dir is not None:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        ax = axes[0]
        ax.scatter(p_tr[:, 0], p_tr[:, 1], s=8, c="#c8c8c8", label="train normal (PCA fit)", linewidths=0)
        if len(p_no):
            ax.scatter(p_no[:, 0], p_no[:, 1], s=10, c=COLOR_TEXTURE, label="test normal", linewidths=0, alpha=0.8)
        if len(p_de):
            ax.scatter(p_de[:, 0], p_de[:, 1], s=14, c=COLOR_OBJECT, label="defective", edgecolors="white",
                       linewidths=0.6)
        evr = result["pca_explained_variance_ratio"]
        ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}% var.)", color=INK_2)
        ax.set_ylabel(f"PC2 ({100 * evr[1]:.1f}% var.)", color=INK_2)
        ax.set_title(f"{category}: PCA fitted on normal train patches", color=INK, fontsize=10)
        ax.legend(fontsize=8, frameon=False)
        ax = axes[1]
        if tsne_xy is not None:
            n_no = len(i_no)
            ax.scatter(tsne_xy[:n_no, 0], tsne_xy[:n_no, 1], s=10, c=COLOR_TEXTURE, label="test normal",
                       linewidths=0, alpha=0.8)
            ax.scatter(tsne_xy[n_no:, 0], tsne_xy[n_no:, 1], s=14, c=COLOR_OBJECT, label="defective",
                       edgecolors="white", linewidths=0.6)
            ax.legend(fontsize=8, frameon=False)
        ax.set_title(f"{category}: t-SNE (unsupervised; colour = label)", color=INK, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for a in axes:
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
        fig.suptitle(f"{feature} patch features · patch 1-NN AUROC {result['patch_1nn_auroc']:.3f}",
                     fontsize=9, color=INK_2)
        fig.tight_layout()
        fig.savefig(fig_dir / f"fig_projection_{feature}_{category}.png", dpi=150)
        plt.close(fig)
    return result


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_counts(rows: List[Dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt

    cats = [r["category"] for r in rows]
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(cats) + 2), 4))
    bottom = np.zeros(len(cats))
    for key, color, label in (("train_normal", COLOR_TEXTURE, "train normal"),
                              ("test_normal", COLOR_THIRD, "test normal"),
                              ("test_anomalous", COLOR_OBJECT, "test anomalous")):
        vals = np.asarray([r[key] for r in rows], dtype=float)
        ax.bar(x, vals, bottom=bottom, color=color, label=label, width=0.7, edgecolor="white", linewidth=2)
        bottom += vals
    for xi, total in zip(x, bottom):
        ax.text(xi, total, f"{int(total)}", ha="center", va="bottom", fontsize=7, color=INK_2)
    n_tex = sum(1 for r in rows if r["group"] == "texture")
    if 0 < n_tex < len(rows):
        ax.axvline(n_tex - 0.5, color=INK_2, linewidth=0.8, linestyle=":")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=45, ha="right")
    ax.set_ylabel("images", color=INK_2)
    ax.set_title("Images per category and split (textures left of the dotted line, objects right)",
                 fontsize=10, color=INK, pad=22)
    ax.legend(fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_defect_types(rows: List[Dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt

    n = len(rows)
    ncols = min(5, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.4 * nrows), squeeze=False)
    for ax, row in zip(axes.ravel(), rows):
        items = sorted(row["defect_types"].items(), key=lambda kv: -kv[1])
        color = COLOR_TEXTURE if row["group"] == "texture" else COLOR_OBJECT
        ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color=color, height=0.7,
                edgecolor="white", linewidth=2)
        for i, (_, v) in enumerate(items[::-1]):
            ax.text(v, i, f" {v}", va="center", fontsize=7, color=INK_2)
        ax.set_title(f"{row['category']} ({row['group']})", fontsize=9, color=INK)
        _style(ax)
        ax.grid(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle("Anomalous test images per defect type", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_defect_sizes(size_rows: List[Dict[str, Any]], cats: List[str], bins: Dict[str, Any], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(cats) + 2), 4))
    rng = np.random.RandomState(0)
    data = []
    for i, cat in enumerate(cats):
        vals = np.asarray([r["area_fraction"] for r in size_rows if r["category"] == cat and r["area_fraction"] > 0])
        data.append(vals)
        if vals.size:
            color = COLOR_TEXTURE if group_of(cat) == "texture" else COLOR_OBJECT
            ax.scatter(i + rng.uniform(-0.18, 0.18, vals.size), vals, s=9, c=color, linewidths=0, alpha=0.6)
    ax.boxplot([d if d.size else np.array([np.nan]) for d in data], positions=np.arange(len(cats)), widths=0.5,
               showfliers=False, medianprops={"color": INK, "linewidth": 1.2},
               boxprops={"color": INK_2}, whiskerprops={"color": INK_2}, capprops={"color": INK_2})
    for edge, name in zip(bins.get("edges", []), ("small | medium", "medium | large")):
        ax.axhline(edge, color=INK_2, linewidth=0.8, linestyle="--")
        ax.text(1.0, edge, f" {name}\n ({100 * edge:.2f}%)", fontsize=7, color=INK_2, va="center", ha="left",
                transform=ax.get_yaxis_transform())
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, rotation=45, ha="right")
    ax.set_ylabel("defect area / image area (log)", color=INK_2)
    ax.set_title("Defect size per category (one dot per anomalous test image)", fontsize=10, color=INK)
    _style(ax)
    fig.tight_layout(rect=(0, 0, 0.9, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_characterization(rows: List[Dict[str, Any]], path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for group, color in (("texture", COLOR_TEXTURE), ("object", COLOR_OBJECT)):
        sub = [r for r in rows if r["group"] == group and "mean_image_structure" in r]
        if not sub:
            continue
        xs = [r["stationarity_cv"] for r in sub]
        ys = [r["mean_image_structure"] for r in sub]
        ax.scatter(xs, ys, s=60, c=color, label=group, edgecolors="white", linewidths=2)
        for r, xv, yv in zip(sub, xs, ys):
            ax.annotate(r["category"], (xv, yv), textcoords="offset points", xytext=(5, 3), fontsize=7, color=INK_2)
    ax.set_xlabel("spatial non-stationarity (CV of 4x4 block means)", color=INK_2)
    ax.set_ylabel("structure surviving averaging (mean-image std / image std)", color=INK_2)
    ax.set_title("Texture vs object characterisation (train normals)", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    ax.grid(True, color="#e6e6e6", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_examples(root: Path, invs: Dict[str, Dict[str, Any]], path: Path, seed: int) -> None:
    import matplotlib.pyplot as plt

    cats = list(invs)
    fig, axes = plt.subplots(len(cats), 3, figsize=(6.6, 2.2 * len(cats)), squeeze=False)
    rng = np.random.RandomState(seed)
    for row_axes, cat in zip(axes, cats):
        inv = invs[cat]
        good = inv["test"].get("good", []) or inv["train"].get("good", [])
        defects = [(d, p) for d, ps in inv["test"].items() if d != "good" for p in ps if inv["masks"].get(str(p))]
        panels = []
        if good:
            panels.append(("normal", good[int(rng.randint(len(good)))], None))
        if defects:
            d, p = defects[int(rng.randint(len(defects)))]
            mask = np.asarray(Image.open(inv["masks"][str(p)]).convert("L")) > 127
            panels.append((f"defect: {d}", p, None))
            panels.append(("mask contour", p, mask))
        for ax in row_axes:
            ax.axis("off")
        for ax, (title, img_path, mask) in zip(row_axes, panels):
            img = Image.open(img_path).convert("RGB")
            ax.imshow(img)
            if mask is not None:
                ax.contour(mask.astype(float), levels=[0.5], colors=[COLOR_OBJECT], linewidths=1.2)
            ax.set_title(f"{cat} · {title}", fontsize=7, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def _write_csv(path: Path, rows: List[Dict[str, Any]], fields: Optional[List[str]] = None) -> None:
    if not rows:
        path.write_text("")
        return
    fields = fields or list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in row.items()})


def _md_table(header: List[str], rows: List[List[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def _fmt_pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def write_markdown(summary: Dict[str, Any], path: Path) -> None:
    counts = summary["counts"]
    lines = [
        "# MVTec AD — EDA summary (generated by `python -m scripts.run_eda`)",
        "",
        f"Dataset root: `{summary['dataset_root']}` · categories: {len(counts)} · "
        "regenerate instead of editing by hand.",
        "",
        "## Counts",
        "",
        _md_table(
            ["category", "group", "train normal", "test normal", "test anomalous", "anomalous share of test",
             "defect types", "masks missing"],
            [[r["category"], r["group"], r["train_normal"], r["test_normal"], r["test_anomalous"],
              _fmt_pct(r["test_anomalous"] / max(1, r["test_normal"] + r["test_anomalous"])),
              r["n_defect_types"], r["masks_missing"]] for r in counts],
        ),
        "",
    ]
    tot = summary["totals"]
    lines += [
        f"Totals: {tot['train_normal']} train (all normal), {tot['test_normal']} normal + "
        f"{tot['test_anomalous']} anomalous test images; anomalous share of test = "
        f"{_fmt_pct(tot['test_anomalous'] / max(1, tot['test_normal'] + tot['test_anomalous']))}.",
        "",
        "## Defect size (mask area / image area, anomalous test images)",
        "",
    ]
    ds = summary["defect_size_by_category"]
    lines.append(_md_table(
        ["category", "n", "median", "p10", "p90", "share small / medium / large", "mean #regions"],
        [[c, v["n"], _fmt_pct(v["median"]), _fmt_pct(v["p10"]), _fmt_pct(v["p90"]),
          " / ".join(_fmt_pct(v["bin_share"].get(k, 0.0)) for k in ("small", "medium", "large")),
          f"{v['mean_regions']:.2f}"] for c, v in ds.items()],
    ))
    edges = summary["size_bins"].get("edges", [])
    if edges:
        lines += ["", f"Size bins (global terciles): small ≤ {_fmt_pct(edges[0])} < medium ≤ "
                      f"{_fmt_pct(edges[1])} < large."]
    lines += ["", "## Native resolution", ""]
    lines.append(_md_table(
        ["category", "sizes (W×H: count)", "modes"],
        [[r["category"], ", ".join(f"{k}: {v}" for k, v in r["sizes"].items()),
          ", ".join(f"{k}: {v}" for k, v in r["modes"].items())] for r in summary["resolution"]],
    ))
    lines += ["", "## Texture vs object characterisation (train normals)", ""]
    ch = summary["characterization"]
    lines.append(_md_table(
        ["category", "group", "n", "intensity mean", "intensity std", "colourfulness", "entropy (bits)",
         "edge density", "non-stationarity", "mean-image structure"],
        [[r["category"], r["group"], r["n_images"], f"{r['intensity_mean']:.1f}", f"{r['intensity_std']:.1f}",
          f"{r['colorfulness']:.1f}", f"{r['entropy_bits']:.2f}", f"{r['edge_density']:.3f}",
          f"{r['stationarity_cv']:.3f}", f"{r.get('mean_image_structure', float('nan')):.3f}"] for r in ch],
    ))
    gm = summary.get("characterization_group_means", {})
    if gm:
        lines += ["", "Group means: " + "; ".join(
            f"{g}: non-stationarity {v['stationarity_cv']:.3f}, mean-image structure {v['mean_image_structure']:.3f}"
            for g, v in gm.items())]
    proj = summary.get("projections", [])
    if proj:
        lines += ["", "## Patch-feature projections (descriptive)", ""]
        lines.append(_md_table(
            ["category", "feature", "dim", "train patches", "test-normal patches", "defective patches",
             "PC1+PC2 var.", "patch 1-NN AUROC"],
            [[p["category"], p["feature"], p["feature_dim"], p["n_train_patches"], p["n_test_normal_patches"],
              p["n_defect_patches"], _fmt_pct(sum(p["pca_explained_variance_ratio"])),
              f"{p['patch_1nn_auroc']:.3f}"] for p in proj],
        ))
    lines += ["", "## Figures", ""] + [f"- `figures/{name}`" for name in summary.get("figures", [])]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="MVTec AD exploratory data analysis (Phase 1).")
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--dataset-root", default=None, help="default: config 'dataset_root'")
    p.add_argument("--categories", nargs="*", default=None, help="default: config 'categories'")
    p.add_argument("--output-dir", default="./results/eda")
    p.add_argument("--max-char-images", type=int, default=40, help="train normals per category for characterisation")
    p.add_argument("--no-projections", action="store_true")
    p.add_argument("--projection-categories", nargs="*", default=["carpet", "leather", "bottle", "metal_nut"],
                   help="categories for feature projections (default: the 4 dev categories)")
    p.add_argument("--feature", choices=["classic", "deep"], default="classic")
    p.add_argument("--defect-fraction", type=float, default=0.25,
                   help="a test patch is 'defective' if at least this fraction lies inside the mask")
    p.add_argument("--max-train-images", type=int, default=40, help="train normals used to fit scaler + PCA")
    p.add_argument("--max-points", type=int, default=1500, help="max points per group in the scatter / t-SNE")
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    config = load_config(args.config)
    root = Path(args.dataset_root or config.get("dataset_root", "./MVTecAD"))
    requested = list(args.categories or config.get("categories", TEXTURE_CATEGORIES + OBJECT_CATEGORIES))
    # textures first, then objects, keeping the canonical order
    order = TEXTURE_CATEGORIES + OBJECT_CATEGORIES
    cats = sorted(requested, key=lambda c: (order.index(c) if c in order else len(order), c))

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_figures:
        fig_dir.mkdir(parents=True, exist_ok=True)
        import matplotlib
        matplotlib.use("Agg")

    invs = {c: list_category(root, c) for c in cats}
    counts = [count_rows(c, invs[c]) for c in cats]
    resolution = [resolution_rows(c, invs[c]) for c in cats]
    sizes: List[Dict[str, Any]] = []
    for c in cats:
        sizes.extend(defect_size_rows(c, invs[c]))
    bins = size_bins([r["area_fraction"] for r in sizes])
    for r in sizes:
        r["size_bin"] = assign_bin(r["area_fraction"], bins["edges"])
    characterization = [characterize(c, invs[c]["train"].get("good", []), args.max_char_images) for c in cats]

    def _ds(vals_rows):
        vals = np.asarray([r["area_fraction"] for r in vals_rows], dtype=float)
        if vals.size == 0:
            return {"n": 0, "median": float("nan"), "p10": float("nan"), "p90": float("nan"),
                    "mean_regions": float("nan"), "bin_share": {}}
        bc = Counter(r["size_bin"] for r in vals_rows)
        return {"n": int(vals.size), "median": float(np.median(vals)), "p10": float(np.percentile(vals, 10)),
                "p90": float(np.percentile(vals, 90)),
                "mean_regions": float(np.mean([r["n_regions"] for r in vals_rows])),
                "bin_share": {k: bc.get(k, 0) / vals.size for k in ("small", "medium", "large")}}

    defect_size_by_category = {c: _ds([r for r in sizes if r["category"] == c]) for c in cats}
    defect_type_rows = []
    for c in cats:
        for d, n in counts[cats.index(c)]["defect_types"].items():
            sub = [r for r in sizes if r["category"] == c and r["defect_type"] == d]
            stats = _ds(sub)
            defect_type_rows.append({"category": c, "group": group_of(c), "defect_type": d, "n_images": n,
                                     "n_masks": stats["n"], "area_median": stats["median"],
                                     "area_p90": stats["p90"], "mean_regions": stats["mean_regions"]})

    group_means: Dict[str, Dict[str, float]] = {}
    for g in ("texture", "object"):
        sub = [r for r in characterization if r["group"] == g and "mean_image_structure" in r]
        if sub:
            group_means[g] = {k: float(np.mean([r[k] for r in sub]))
                              for k in ("stationarity_cv", "mean_image_structure", "edge_density", "colorfulness")}

    totals = {k: int(sum(r[k] for r in counts)) for k in ("train_normal", "test_normal", "test_anomalous")}
    summary: Dict[str, Any] = {
        "dataset_root": str(root),
        "categories": cats,
        "counts": counts,
        "totals": totals,
        "resolution": resolution,
        "size_bins": bins,
        "defect_size_by_category": defect_size_by_category,
        "characterization": characterization,
        "characterization_group_means": group_means,
        "projections": [],
        "figures": [],
    }

    if not args.no_figures:
        plot_counts(counts, fig_dir / "fig_counts.png")
        plot_defect_types(counts, fig_dir / "fig_defect_types.png")
        plot_defect_sizes(sizes, cats, bins, fig_dir / "fig_defect_sizes.png")
        plot_characterization(characterization, fig_dir / "fig_characterization.png")
        plot_examples(root, invs, fig_dir / "fig_examples.png", args.seed)

    if not args.no_projections:
        for c in [c for c in args.projection_categories if c in cats]:
            print(f"[eda] projection {c} ({args.feature})")
            summary["projections"].append(project_category(
                root, c, config, args.feature, args.defect_fraction, args.max_train_images,
                args.max_points, args.seed, None if args.no_figures else fig_dir))
        (out_dir / f"projection_stats_{args.feature}.json").write_text(json.dumps(summary["projections"], indent=2))

    if not args.no_figures:
        summary["figures"] = sorted(p.name for p in fig_dir.glob("fig_*.png"))

    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "size_bins.json").write_text(json.dumps(bins, indent=2))
    _write_csv(out_dir / "counts.csv", counts)
    _write_csv(out_dir / "defect_types.csv", defect_type_rows)
    _write_csv(out_dir / "defect_sizes.csv", sizes)
    _write_csv(out_dir / "resolution.csv", resolution)
    _write_csv(out_dir / "characterization.csv", characterization)
    write_markdown(summary, out_dir / "eda_summary.md")

    print(f"[eda] {len(cats)} categories | train {totals['train_normal']} | test normal {totals['test_normal']} "
          f"| test anomalous {totals['test_anomalous']} | size bins {bins.get('edges')}")
    print(f"[eda] -> {out_dir}")


if __name__ == "__main__":
    main()
