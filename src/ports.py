"""Ports (interfaces) for the anomaly-detection pipeline.

These are typing-only ``Protocol`` definitions (see ``docs/ARCHITECTURE.md``).
They define the contract that feature extractors, reducers, detectors, routers
and evaluation protocols must satisfy, so that implementations (framings A/B/C
now, D/E later) can be plugged in without changing the core.

Runtimes are duck-typed: a class conforms if it implements the methods below.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, Sequence, Tuple

import numpy as np


class FeatureExtractor(Protocol):
    """Maps one dataset sample to a patch/global feature matrix (N, D)."""

    name: str

    def extract_one(self, sample: Any) -> np.ndarray:
        ...


class Reducer(Protocol):
    """Fits on normal training patches and reduces their dimensionality."""

    def fit_transform(self, train_patches: np.ndarray) -> np.ndarray:
        ...

    def transform(self, patches: np.ndarray) -> np.ndarray:
        ...


class PatchDetector(Protocol):
    """Scores patches against a bank of normal training patches."""

    def score(self, patches) -> Tuple[float, np.ndarray]:
        ...

    def memory_bytes(self) -> int:
        ...


class CategoryRouter(Protocol):
    """Predicts the product category of an image (used by framing E / R6)."""

    def fit(self, images_by_category: Dict[str, Sequence[Any]]) -> "CategoryRouter":
        ...

    def predict(self, sample: Any) -> str:
        ...


class EvaluationProtocol(Protocol):
    """Drives fit/evaluate of a built pipeline on a dataset split."""

    def run(self, pipeline_factory, dataset, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ...
