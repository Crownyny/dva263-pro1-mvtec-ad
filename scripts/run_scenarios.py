"""Evaluate combined acquisition scenarios with image and pixel metrics."""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from joblib import Parallel, delayed
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler

from src.classic_features import extract_classic_patch_descriptors
from src.dataset import MVTecDataset
from src.deep_features import DeepFeatureExtractor
from src.experiment import configure_determinism, load_config, save_json, set_seed
from src.memory_bank import MemoryBank
from src.metrics import (
    aupro,
    f1_at_best_threshold,
    image_auroc,
    pixel_auroc,
    upsample_score_map,
)
from src.scenarios import SCENARIOS, Scenario, apply_scenario_pair


OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}


def _grid_from_len(num_patches: int) -> Tuple[int, int]:
    side = int(round(np.sqrt(num_patches)))
    if side * side != num_patches:
        raise ValueError(f"Patch score count {num_patches} is not a perfect square")
    return side, side


def _classic_from_item(dataset: MVTecDataset, idx: int, classic_kwargs: dict) -> np.ndarray:
    item = dataset[idx]
    return extract_classic_patch_descriptors(
        item["classic_gray"],
        rgb_img=item["classic_rgb"],
        **classic_kwargs,
    )


def _classic_from_scenario(
    base_ds: MVTecDataset,
    idx: int,
    scenario: Scenario,
    seed: int,
    classic_kwargs: dict,
):
    item = base_ds.samples[idx]
    img = Image.open(item["path"]).convert("RGB")
    img = base_ds.base_transform(img)
    mask = base_ds.get_mask(idx)
    img, mask = apply_scenario_pair(img, mask, scenario, seed=seed + idx)
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    rgb = np.asarray(img, dtype=np.uint8)
    features = extract_classic_patch_descriptors(gray, rgb_img=rgb, **classic_kwargs)
    return features, mask


class ScenarioView(Dataset):
    """Test view that applies a combined scenario to image and mask."""

    def __init__(self, base_ds: MVTecDataset, scenario: Scenario, seed: int = 0):
        self.base_ds = base_ds
        self.scenario = scenario
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.base_ds.samples[idx]
        img = Image.open(item["path"]).convert("RGB")
        img = self.base_ds.base_transform(img)
        mask = self.base_ds.get_mask(idx)
        img, mask = apply_scenario_pair(img, mask, self.scenario, seed=self.seed + idx)
        return {
            "deep_tensor": self.base_ds.deep_transform(img),
            "label": item["label"],
            "mask": torch.from_numpy(mask),
        }


def build_classic_bank(
    train_ds: MVTecDataset,
    classic_kwargs: dict,
    n_jobs: int,
    device: torch.device,
):
    features = Parallel(n_jobs=n_jobs)(
        delayed(_classic_from_item)(train_ds, i, classic_kwargs)
        for i in range(len(train_ds))
    )
    patches = np.vstack(features)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(patches)
    bank = MemoryBank(torch.from_numpy(scaled), device=device)
    return bank, scaler, int(patches.shape[1])


def build_deep_bank(
    train_ds: MVTecDataset,
    extractor: DeepFeatureExtractor,
    device: torch.device,
    batch_size: int = 16,
) -> MemoryBank:
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=2)
    patches_list = []
    with torch.no_grad():
        for batch in loader:
            x = batch["deep_tensor"].to(device)
            patches = extractor(x)
            patches_list.append(patches.reshape(-1, extractor.output_dim).cpu())
    return MemoryBank(torch.cat(patches_list, dim=0), device=device)


@torch.no_grad()
def evaluate_scenario(
    test_ds: MVTecDataset,
    scenario: Scenario,
    seed: int,
    extractor: DeepFeatureExtractor,
    deep_bank: MemoryBank,
    classic_bank: MemoryBank,
    classic_scaler: StandardScaler,
    classic_kwargs: dict,
    device: torch.device,
    crop_size: int,
    n_jobs: int,
    aupro_thresholds: int,
) -> Dict[str, Dict[str, float]]:
    view = ScenarioView(test_ds, scenario, seed=seed)
    loader = DataLoader(view, batch_size=16, shuffle=False, num_workers=0)

    deep_scores: List[float] = []
    deep_patches: List[np.ndarray] = []
    labels: List[int] = []
    masks: List[np.ndarray] = []

    for batch in loader:
        x = batch["deep_tensor"].to(device)
        patches = extractor(x)
        for i in range(patches.shape[0]):
            score, patch = deep_bank.score_test_image(patches[i].cpu())
            deep_scores.append(float(score))
            deep_patches.append(patch.numpy())
            labels.append(int(batch["label"][i]))
            masks.append(batch["mask"][i].numpy())

    classic_results = Parallel(n_jobs=n_jobs)(
        delayed(_classic_from_scenario)(
            test_ds, i, scenario, seed, classic_kwargs
        )
        for i in range(len(test_ds))
    )
    classic_scores: List[float] = []
    classic_patches: List[np.ndarray] = []
    for features, _ in classic_results:
        scaled = classic_scaler.transform(features)
        score, patch = classic_bank.score_test_image(torch.from_numpy(scaled))
        classic_scores.append(float(score))
        classic_patches.append(patch.numpy())

    def compute(scores: List[float], patches_list: List[np.ndarray]) -> Dict[str, float]:
        maps = [
            upsample_score_map(p, _grid_from_len(len(p)), (crop_size, crop_size))
            for p in patches_list
        ]
        return {
            "image_auroc": float(image_auroc(labels, scores)),
            "pixel_auroc": float(pixel_auroc(maps, masks)),
            "aupro": float(aupro(maps, masks, n_thresholds=aupro_thresholds)),
            "f1": float(f1_at_best_threshold(labels, scores)["f1"]),
        }

    return {
        "deep_1536d": compute(deep_scores, deep_patches),
        "classic_112d": compute(classic_scores, classic_patches),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Combined acquisition scenario benchmark.")
    parser.add_argument("--category", default="carpet")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--output-dir", default="./results/scenarios")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aupro-thresholds", type=int, default=30)
    parser.add_argument("--scenarios", nargs="+", default=None,
                        help="Subset of scenarios to run, e.g. baseline photometric.")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse scenarios already saved in the output JSON.")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(args.seed)
    configure_determinism()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    letterbox = bool(config.get("letterbox_objects", False)) and (args.category in OBJECT_CATEGORIES)
    preprocess_steps = config.get("preprocess_steps", [])
    classic_kwargs = dict(config.get("classic", {}))

    train_ds = MVTecDataset(
        config.get("dataset_root", "./MVTecAD"),
        args.category,
        split="train",
        resize_size=config.get("resize_size", 256),
        crop_size=config.get("crop_size", 224),
        letterbox=letterbox,
        augment=config.get("augment", False),
        augment_profile=config.get("augment_profile", "standard"),
        augment_strength=config.get("augment_strength", 0.5),
        augmentation_policy=config.get("augmentation_policy", "global"),
        preprocess_steps=preprocess_steps,
        seed=args.seed,
    )
    test_ds = MVTecDataset(
        config.get("dataset_root", "./MVTecAD"),
        args.category,
        split="test",
        resize_size=config.get("resize_size", 256),
        crop_size=config.get("crop_size", 224),
        letterbox=letterbox,
        augment=False,
        preprocess_steps=preprocess_steps,
        seed=args.seed,
    )

    classic_bank, classic_scaler, classic_dim = build_classic_bank(
        train_ds, classic_kwargs, config.get("n_jobs", 8), device
    )
    print(f"Classic bank: {classic_bank.num_samples} patches, dim={classic_dim}")

    extractor = DeepFeatureExtractor(
        device=device,
        use_neighborhood_pooling=True,
        layers=config.get("deep_layers", ["layer2", "layer3"]),
        scales=config.get("deep_scales", [1.0]),
    )
    deep_bank = build_deep_bank(train_ds, extractor, device)
    print(f"Deep bank: {deep_bank.num_samples} patches, dim={extractor.output_dim}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = output_dir / f"{args.category}_scenarios.json"

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    if args.resume and output_json.exists():
        with open(output_json, "r", encoding="utf-8") as handle:
            existing = json.load(handle)
        results = existing.get("scenarios", {})
        print(f"Resuming with {len(results)} existing scenarios")

    selected = args.scenarios if args.scenarios else list(SCENARIOS.keys())
    for name in selected:
        if name not in SCENARIOS:
            raise ValueError(f"Unknown scenario: {name}")
        if name in results:
            print(f"Skipping {name} (already saved)")
            continue
        print(f"\n--- scenario: {name} ---")
        results[name] = evaluate_scenario(
            test_ds=test_ds,
            scenario=SCENARIOS[name],
            seed=args.seed,
            extractor=extractor,
            deep_bank=deep_bank,
            classic_bank=classic_bank,
            classic_scaler=classic_scaler,
            classic_kwargs=classic_kwargs,
            device=device,
            crop_size=config.get("crop_size", 224),
            n_jobs=config.get("n_jobs", 8),
            aupro_thresholds=args.aupro_thresholds,
        )
        for model, values in results[name].items():
            print(
                f"  {model:<12} image={values['image_auroc']:.4f} "
                f"pixel={values['pixel_auroc']:.4f} "
                f"aupro={values['aupro']:.4f} f1={values['f1']:.4f}"
            )
        # Checkpoint after every scenario so a restart does not lose progress.
        save_json(
            {
                "category": args.category,
                "preprocess_steps": preprocess_steps,
                "augment_profile": config.get("augment_profile", "standard"),
                "scenarios": results,
            },
            str(output_json),
        )
        print(f"  checkpoint saved: {output_json}")

    scenario_names = [name for name in SCENARIOS if name in results]
    results = {name: results[name] for name in scenario_names}
    save_json(
        {
            "category": args.category,
            "preprocess_steps": preprocess_steps,
            "augment_profile": config.get("augment_profile", "standard"),
            "scenarios": results,
        },
        str(output_json),
    )
    x = np.arange(len(scenario_names))
    width = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(16, 5), dpi=150)
    for ax, metric, title in zip(
        axes,
        ["image_auroc", "aupro"],
        ["Image AUROC", "AUPRO"],
    ):
        ax.bar(
            x - 1.5 * width,
            [results[s]["deep_1536d"][metric] for s in scenario_names],
            width,
            label="Deep 1536D",
            color="#1D3557",
        )
        ax.bar(
            x - 0.5 * width,
            [results[s]["classic_112d"][metric] for s in scenario_names],
            width,
            label="Classic 112D",
            color="#E63946",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(scenario_names, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0.4, 1.02)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.suptitle(f"Combined acquisition scenarios — {args.category}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / f"{args.category}_scenarios.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {output_dir / f'{args.category}_scenarios.json'}")


if __name__ == "__main__":
    main()
