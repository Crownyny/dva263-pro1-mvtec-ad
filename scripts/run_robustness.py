"""Robustness evaluation of the deep memory-bank detector under acquisition corruptions."""
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.corruption import AVAILABLE_CORRUPTIONS, apply_corruption
from src.dataset import MVTecDataset
from src.deep_features import DeepFeatureExtractor
from src.experiment import configure_determinism, load_config, save_json, set_seed
from src.memory_bank import MemoryBank
from src.metrics import image_auroc


class CorruptedTestView(Dataset):
    """Test view that applies one acquisition corruption on top of the base transform."""

    def __init__(self, base_ds: MVTecDataset, corruption: Optional[str] = None,
                 severity: float = 0.0, seed: int = 0):
        self.base_ds = base_ds
        self.corruption = corruption
        self.severity = float(severity)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item = self.base_ds.samples[idx]
        img = Image.open(item["path"]).convert("RGB")
        img = self.base_ds.base_transform(img)
        if self.corruption:
            rng = np.random.RandomState(self.seed + idx)
            img = apply_corruption(img, self.corruption, self.severity, rng)
        return {
            "deep_tensor": self.base_ds.deep_transform(img),
            "label": item["label"],
        }


def build_memory_bank(train_ds: MVTecDataset, extractor: DeepFeatureExtractor,
                      device: torch.device, batch_size: int = 16) -> MemoryBank:
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    patches_list = []
    with torch.no_grad():
        for batch in loader:
            x = batch["deep_tensor"].to(device)
            patches = extractor(x)
            patches_list.append(patches.reshape(-1, extractor.output_dim).cpu())
    return MemoryBank(torch.cat(patches_list, dim=0), device=device)


@torch.no_grad()
def score_dataset(dataset: Dataset, extractor: DeepFeatureExtractor,
                  bank: MemoryBank, device: torch.device,
                  batch_size: int = 16):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    scores: List[float] = []
    labels: List[int] = []
    for batch in loader:
        x = batch["deep_tensor"].to(device)
        patches = extractor(x)
        for i in range(patches.shape[0]):
            score, _ = bank.score_test_image(patches[i].cpu())
            scores.append(float(score))
            labels.append(int(batch["label"][i]))
    return scores, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness to acquisition corruptions.")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--corruptions", nargs="+", default=[
        "gaussian_blur", "motion_blur", "gaussian_noise",
        "perspective", "jpeg", "brightness",
    ])
    parser.add_argument("--severities", nargs="+", type=float, default=[0.3, 0.6])
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment-profile", choices=["standard", "industrial", "none"], default=None)
    parser.add_argument("--augment-strength", type=float, default=None)
    parser.add_argument("--preprocess-steps", nargs="+", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.augment_profile:
        config["augment_profile"] = args.augment_profile
    if args.augment_strength is not None:
        config["augment_strength"] = args.augment_strength
    if args.preprocess_steps:
        config["preprocess_steps"] = args.preprocess_steps
    set_seed(args.seed)
    configure_determinism()

    object_categories = {
        "bottle", "cable", "capsule", "hazelnut", "metal_nut",
        "pill", "screw", "toothbrush", "transistor", "zipper",
    }
    letterbox = bool(config.get("letterbox_objects", False)) and (args.category in object_categories)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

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
        preprocess_steps=config.get("preprocess_steps", []),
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
        preprocess_steps=config.get("preprocess_steps", []),
        seed=args.seed,
    )

    extractor = DeepFeatureExtractor(
        device=device,
        use_neighborhood_pooling=True,
        layers=config.get("deep_layers", ["layer2", "layer3"]),
        scales=config.get("deep_scales", [1.0]),
    )
    print(f"Feature dimension: {extractor.output_dim}")

    bank = build_memory_bank(train_ds, extractor, device)
    print(f"Memory bank: {bank.num_samples} patches")

    clean_scores, labels = score_dataset(test_ds, extractor, bank, device)
    clean_auroc = image_auroc(labels, clean_scores)
    print(f"Clean image AUROC: {clean_auroc:.4f}")

    results: Dict[str, Dict[str, float]] = {}
    for corruption in args.corruptions:
        if corruption not in AVAILABLE_CORRUPTIONS:
            raise ValueError(f"Unknown corruption: {corruption}")
        results[corruption] = {}
        for severity in args.severities:
            view = CorruptedTestView(
                test_ds,
                corruption=corruption,
                severity=severity,
                seed=args.seed,
            )
            scores, labels = score_dataset(view, extractor, bank, device)
            auroc = image_auroc(labels, scores)
            results[corruption][f"{severity:.2f}"] = auroc
            print(f"  {corruption:<16} severity={severity:.2f}  AUROC={auroc:.4f}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "category": args.category,
        "clean_auroc": clean_auroc,
        "corruptions": results,
        "letterbox": letterbox,
        "augment_profile": config.get("augment_profile", "standard"),
        "preprocess_steps": config.get("preprocess_steps", []),
        "config": config,
    }
    save_json(payload, str(output_dir / f"robustness_{args.category}.json"))

    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.axhline(clean_auroc, linestyle="--", color="black", label="clean")
    for corruption, values in results.items():
        y = [values[f"{s:.2f}"] for s in args.severities]
        ax.plot(args.severities, y, marker="o", label=corruption)
    ax.set_xlabel("Corruption severity")
    ax.set_ylabel("Image AUROC")
    ax.set_ylim(0.5, 1.01)
    ax.set_title(f"Robustness to acquisition corruptions — {args.category}")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / f"robustness_{args.category}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_dir / f'robustness_{args.category}.json'}")


if __name__ == "__main__":
    main()
