"""Registry: maps canonical component names to implementations.

This is the composition seam (see ``docs/ARCHITECTURE.md``). Framings D/E add
new entries here (e.g. ``"dinov2"`` extractor, ``"linear"`` router) without
touching the core pipeline or the runners.

Factories are lazy (import inside the function) to keep import cost low and to
avoid import cycles.
"""
from __future__ import annotations

from typing import Any, Callable, Dict


def _extractor_classic(**kwargs: Any):
    from src.adapters import ClassicalExtractor

    return ClassicalExtractor(**kwargs)


def _extractor_deep(**kwargs: Any):
    from src.adapters import DeepExtractor

    return DeepExtractor(**kwargs)


def _reducer_none(**kwargs: Any):
    from src.adapters import IdentityReducer

    return IdentityReducer()


def _reducer_standardize(**kwargs: Any):
    from src.adapters import StandardizeReducer

    return StandardizeReducer()


def _reducer_pca(**kwargs: Any):
    from src.adapters import PCAReducer

    return PCAReducer(**kwargs)


def _detector_knn(features, **kwargs: Any):
    from src.detectors import KNNBank

    return KNNBank(features, **kwargs)


def _detector_coreset(features, **kwargs: Any):
    from src.adapters import CoresetKNN

    return CoresetKNN(features, **kwargs)


def _detector_mahalanobis(features, **kwargs: Any):
    from src.detectors import MahalanobisDetector

    return MahalanobisDetector(features, **kwargs)


EXTRACTORS: Dict[str, Callable[..., Any]] = {
    "classic": _extractor_classic,
    "deep": _extractor_deep,
}

REDUCERS: Dict[str, Callable[..., Any]] = {
    "none": _reducer_none,
    "standardize": _reducer_standardize,
    "pca": _reducer_pca,
}

DETECTORS: Dict[str, Callable[..., Any]] = {
    "knn": _detector_knn,
    "coreset": _detector_coreset,
    "mahalanobis": _detector_mahalanobis,
}

# Framings that are add-ons: filled later, never required by A/B/C.
ROUTERS: Dict[str, Callable[..., Any]] = {}      # framing E / professor rec. R6
PROTOCOLS: Dict[str, Callable[..., Any]] = {}    # framings D / E


def get(table: Dict[str, Callable[..., Any]], name: str) -> Callable[..., Any]:
    """Return a registered factory or fail loudly on an unknown name."""
    if name not in table:
        raise KeyError(f"Unknown component {name!r}; available: {sorted(table)}")
    return table[name]
