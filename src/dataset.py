import os
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional, Sequence

from PIL import Image, ImageEnhance, ImageOps
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

from src.corruption import random_acquisition_augment
from src.enhancement import apply_preprocess_steps


class Letterbox:
    """Resize an image preserving aspect ratio and pad it to a square canvas."""

    def __init__(self, size: int, fill: int = 0, resample: int = Image.BILINEAR):
        self.size = int(size)
        self.fill = fill
        self.resample = resample

    def __call__(self, img: Image.Image) -> Image.Image:
        width, height = img.size
        scale = self.size / max(width, height)
        new_width = max(1, int(round(width * scale)))
        new_height = max(1, int(round(height * scale)))
        resized = img.resize((new_width, new_height), self.resample)
        canvas = Image.new(img.mode, (self.size, self.size), self.fill)
        canvas.paste(
            resized,
            ((self.size - new_width) // 2, (self.size - new_height) // 2),
        )
        return canvas


class MVTecDataset(Dataset):
    """
    Dataset loader for MVTec AD categories (e.g. carpet, bottle).

    Configurable preprocessing:
      - Optional letterbox (aspect-preserving resize + padding) for objects.
      - Otherwise resize to (resize_size, resize_size) then center-crop.
      - Train-only augmentation (rotations, flips, jitter, noise).
      - Deep pipeline: ToTensor() + ImageNet normalization.
      - Classic pipeline: RGB uint8 + grayscale 8-bit (uint8 [0, 255]).
    """

    def __init__(
        self,
        dataset_root: str,
        category: str,
        split: str = "train",
        resize_size: int = 256,
        crop_size: int = 224,
        letterbox: bool = False,
        augment: bool = False,
        augment_profile: str = "standard",
        augment_strength: float = 0.5,
        preprocess_steps: Sequence[str] = (),
        seed: int = 42,
    ):
        super().__init__()
        self.dataset_root = Path(dataset_root)
        self.category = category
        self.split = split
        self.resize_size = int(resize_size)
        self.crop_size = int(crop_size)
        self.letterbox = bool(letterbox)
        self.augment = bool(augment and split == "train")
        self.augment_profile = augment_profile
        self.augment_strength = float(augment_strength)
        self.preprocess_steps = tuple(preprocess_steps)
        self.seed = int(seed)

        self.cat_dir = self.dataset_root / category / split
        if not self.cat_dir.exists():
            raise FileNotFoundError(f"Path not found: {self.cat_dir}")

        self.samples: List[Dict[str, Any]] = []
        self._load_samples()

        if self.letterbox:
            self.base_transform = T.Compose([
                Letterbox(self.crop_size, fill=0, resample=Image.BILINEAR),
            ])
            self.mask_transform = T.Compose([
                Letterbox(self.crop_size, fill=0, resample=Image.NEAREST),
            ])
        else:
            self.base_transform = T.Compose([
                T.Resize(
                    (self.resize_size, self.resize_size),
                    interpolation=T.InterpolationMode.BILINEAR,
                ),
                T.CenterCrop((self.crop_size, self.crop_size)),
            ])
            self.mask_transform = T.Compose([
                T.Resize(
                    (self.resize_size, self.resize_size),
                    interpolation=T.InterpolationMode.NEAREST,
                ),
                T.CenterCrop((self.crop_size, self.crop_size)),
            ])

        # Deep model transformation: ToTensor + ImageNet Normalization.
        self.deep_transform = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _load_samples(self):
        for defect_dir in sorted(self.cat_dir.iterdir()):
            if not defect_dir.is_dir():
                continue
            defect_type = defect_dir.name
            is_anomaly = 0 if defect_type == "good" else 1

            for img_path in sorted(defect_dir.glob("*.png")):
                self.samples.append({
                    "path": str(img_path),
                    "defect_type": defect_type,
                    "label": is_anomaly,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, img: Image.Image, idx: int) -> Image.Image:
        """Deterministic per-sample augmentation.

        Seeding with ``seed + idx`` makes the augmentation reproducible
        regardless of DataLoader worker order, which is important for
        reproducible experiments.
        """
        rng = np.random.RandomState(self.seed + idx)

        angle = int(rng.choice([0, 90, 180, 270]))
        if angle:
            img = img.rotate(angle, expand=False)

        if rng.rand() < 0.5:
            img = ImageOps.mirror(img)
        if rng.rand() < 0.5:
            img = ImageOps.flip(img)

        if rng.rand() < 0.5:
            width, height = img.size
            dx = int(rng.uniform(-0.05, 0.05) * width)
            dy = int(rng.uniform(-0.05, 0.05) * height)
            img = img.transform(
                img.size,
                Image.AFFINE,
                (1, 0, dx, 0, 1, dy),
                resample=Image.BILINEAR,
                fillcolor=0,
            )

        if self.augment_profile == "industrial":
            # Simulate bad photographs: blur, noise, tilt, exposure, JPEG,
            # glare, vignetting, color cast, and partial shadows.
            img = random_acquisition_augment(
                img,
                rng,
                strength=self.augment_strength,
            )
        else:
            # Mild photometric jitter for the standard profile.
            if rng.rand() < 0.5:
                img = ImageEnhance.Brightness(img).enhance(float(rng.uniform(0.9, 1.1)))
            if rng.rand() < 0.5:
                img = ImageEnhance.Contrast(img).enhance(float(rng.uniform(0.9, 1.1)))

            if rng.rand() < 0.3:
                array = np.asarray(img, dtype=np.float32)
                noise = rng.normal(0.0, 3.0, array.shape)
                array = np.clip(array + noise, 0, 255).astype(np.uint8)
                img = Image.fromarray(array)

        return img

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.samples[idx]
        img = Image.open(item["path"]).convert("RGB")

        # Unified spatial transform (crop or letterbox).
        img = self.base_transform(img)

        # Train-only deterministic augmentation.
        if self.augment:
            img = self._augment(img, idx)

        # Deterministic restoration/enhancement chain (train and test).
        if self.preprocess_steps:
            img = apply_preprocess_steps(img, self.preprocess_steps)

        # Deep tensor (C=3, H=crop_size, W=crop_size).
        deep_tensor = self.deep_transform(img)

        # Classic RGB (H, W, 3) and grayscale (H, W) uint8.
        classic_rgb = np.asarray(img, dtype=np.uint8)
        classic_gray = np.asarray(img.convert("L"), dtype=np.uint8)

        return {
            "deep_tensor": deep_tensor,
            "classic_gray": classic_gray,
            "classic_rgb": classic_rgb,
            "label": item["label"],
            "defect_type": item["defect_type"],
            "path": item["path"],
        }

    def mask_path_for(self, image_path: str) -> Optional[Path]:
        """Map a test image path to its MVTec ground-truth mask path.

        MVTec stores masks as:
            <category>/test/<defect_type>/<stem>.png
            <category>/ground_truth/<defect_type>/<stem>_mask.png

        Normal ("good") images do not have a mask, so ``None`` is returned.
        """
        path = Path(image_path)
        if self.split != "test":
            return None
        defect_type = path.parent.name
        if defect_type == "good":
            return None
        return (
            self.dataset_root
            / self.category
            / "ground_truth"
            / defect_type
            / f"{path.stem}_mask.png"
        )

    def get_mask(self, idx: int) -> np.ndarray:
        """Load and align a binary ground-truth mask to the crop grid.

        Returns an all-zero mask when the image is normal or no mask exists.
        """
        item = self.samples[idx]
        mask_path = self.mask_path_for(item["path"])
        if mask_path is None or not mask_path.exists():
            return np.zeros((self.crop_size, self.crop_size), dtype=np.float32)

        mask = Image.open(mask_path).convert("L")
        mask = self.mask_transform(mask)
        array = np.asarray(mask, dtype=np.float32)
        return (array > 127.0).astype(np.float32)
