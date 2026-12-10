"""Per-image inference latency for the configurations the report recommends.

The report's cost axis was memory only, while the introduction promises that
inference cost grows with the bank. This measures what a line would actually
pay: load one image, preprocess it, extract features, reduce, score against the
memory bank.

Latency is reported as the median over repeated single-image calls after a
warm-up, with a device synchronisation around each call so GPU work is not
measured asynchronously.

Example:
    python -m scripts.benchmark_latency --category carpet --n 25
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from src.dataset import MVTecDataset
from src.experiment import configure_determinism, load_config, save_json, set_seed
from src.pipeline import build_pipeline

OBJECT_CATEGORIES = {
    "bottle", "cable", "capsule", "hazelnut", "metal_nut",
    "pill", "screw", "toothbrush", "transistor", "zipper",
}

VARIANTS: List[Dict[str, Any]] = [
    {"name": "classical 112-D", "feature": "classic", "reducer": "standardize", "detector": "knn"},
    {"name": "deep 1536-D", "feature": "deep", "reducer": "standardize", "detector": "knn"},
    {"name": "deep + PCA-128", "feature": "deep", "reducer": "pca",
     "reducer_kwargs": {"n_components": 128}, "detector": "knn"},
    {"name": "deep + PCA-64", "feature": "deep", "reducer": "pca",
     "reducer_kwargs": {"n_components": 64}, "detector": "knn"},
    {"name": "deep + coreset-2000", "feature": "deep", "reducer": "standardize",
     "detector": "coreset", "detector_kwargs": {"coreset_size": 2000}},
]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _hardware() -> Dict[str, Any]:
    """Exact machine description: a latency number without hardware is not reproducible."""
    import platform
    import subprocess

    hardware: Dict[str, Any] = {"python": platform.python_version(), "torch": torch.__version__}
    try:
        for line in subprocess.check_output(["lscpu"], text=True).splitlines():
            if line.startswith("Model name:"):
                hardware["cpu"] = line.split(":", 1)[1].strip()
            elif line.startswith("CPU(s):"):
                hardware["cpu_threads"] = int(line.split(":", 1)[1].strip())
    except Exception:
        pass
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        hardware["gpu"] = props.name
        hardware["gpu_memory_mb"] = int(round(props.total_memory / (1024 ** 2)))
    return hardware


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--category", default="carpet")
    parser.add_argument("--n", type=int, default=25, help="timed images")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", default="results/benchmarks/latency.json")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    set_seed(seed)
    configure_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    letterbox = bool(config.get("letterbox_objects", True)) and args.category in OBJECT_CATEGORIES
    common = dict(
        resize_size=int(config.get("resize_size", 256)),
        crop_size=int(config.get("crop_size", 224)),
        letterbox=letterbox,
        augment_profile=str(config.get("augment_profile", "standard")),
        augment_strength=float(config.get("augment_strength", 0.5)),
        augmentation_policy=str(config.get("augmentation_policy", "per_type")),
        preprocess_steps=tuple(config.get("preprocess_steps", ())),
        seed=seed,
    )

    train_ds = MVTecDataset(config.get("dataset_root", "./MVTecAD"), args.category,
                            split="train", augment=True, **common)
    test_ds = MVTecDataset(config.get("dataset_root", "./MVTecAD"), args.category,
                           split="test", augment=False, **common)
    train_samples = [train_ds[i] for i in range(len(train_ds))]

    rows = []
    for variant in VARIANTS:
        feature_kwargs = (
            dict(config.get("classic", {})) if variant["feature"] == "classic"
            else {"device": device, "layers": tuple(config.get("deep_layers", ("layer2", "layer3"))),
                  "scales": tuple(config.get("deep_scales", (1.0,)))}
        )
        pipe = build_pipeline({
            "feature": variant["feature"],
            "feature_kwargs": feature_kwargs,
            "reducer": variant["reducer"],
            "reducer_kwargs": dict(variant.get("reducer_kwargs", {})),
            "detector": variant["detector"],
            "detector_kwargs": dict(variant.get("detector_kwargs", {})),
            "detector_device": str(device),
        })
        pipe.fit(train_samples, n_jobs=8)

        for i in range(min(args.warmup, len(test_ds))):
            sample = test_ds[i]
            _sync(device)
            pipe.score(sample)
            _sync(device)

        timings = []
        for i in range(args.n):
            sample = test_ds[i % len(test_ds)]
            _sync(device)
            start = time.perf_counter()
            pipe.score(sample)
            _sync(device)
            timings.append((time.perf_counter() - start) * 1000.0)

        row = {
            "name": variant["name"],
            "feature": variant["feature"],
            "reducer": variant["reducer"],
            "detector": variant["detector"],
            "median_ms": float(np.median(timings)),
            "p90_ms": float(np.percentile(timings, 90)),
            "mean_ms": float(np.mean(timings)),
            "bank_mb": float(pipe.memory_bytes()) / (1024 * 1024),
            "n": len(timings),
        }
        rows.append(row)
        print(f"{row['name']:22} median {row['median_ms']:7.1f} ms  "
              f"p90 {row['p90_ms']:7.1f} ms  bank {row['bank_mb']:8.1f} MB")
        del pipe
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {"category": args.category, "device": str(device), "n_images": args.n,
               "hardware": _hardware(), "rows": rows}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    save_json(payload, args.output)
    print(f"[latency] wrote {args.output}")


if __name__ == "__main__":
    main()
