"""Composable pipeline over the ports (see ``docs/ARCHITECTURE.md``).

``Pipeline`` wires an extractor -> reducer -> detector. ``build_pipeline`` builds
one from a dict config using the registry. This is additive: existing runners
still call ``evaluate_category`` unchanged; rewiring them is a separate step.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from src import registry


class Pipeline:
    """Extractor -> Reducer -> Detector, fitted on normal samples only."""

    def __init__(
        self,
        extractor,
        reducer,
        detector_factory: Callable[[torch.Tensor], Any],
        name: str = "pipeline",
    ):
        self.extractor = extractor
        self.reducer = reducer
        self._detector_factory = detector_factory
        self.detector = None
        self.name = name

    @torch.no_grad()
    def fit(self, samples: Sequence[Any], n_jobs: Optional[int] = None) -> "Pipeline":
        if len(samples) == 0:
            raise ValueError("Pipeline.fit requires at least one normal sample")
        samples = list(samples)
        if n_jobs and hasattr(self.extractor, "extract_many"):
            patches = self.extractor.extract_many(samples, n_jobs=n_jobs)
        else:
            patches = np.vstack(
                [np.asarray(self.extractor.extract_one(s), dtype=np.float32) for s in samples]
            )
        reduced = self.reducer.fit_transform(np.asarray(patches, dtype=np.float32))
        self.detector = self._detector_factory(
            torch.from_numpy(np.ascontiguousarray(reduced))
        )
        return self

    def score(self, sample: Any):
        if self.detector is None:
            raise RuntimeError("Pipeline.score called before fit")
        patches = np.asarray(self.extractor.extract_one(sample), dtype=np.float32)
        reduced = self.reducer.transform(patches)
        return self.detector.score(torch.from_numpy(np.ascontiguousarray(reduced)))

    def score_many(self, samples: Sequence[Any], n_jobs: Optional[int] = None):
        """Score a list of samples; parallel extraction when the extractor supports it."""
        if self.detector is None:
            raise RuntimeError("Pipeline.score_many called before fit")
        samples = list(samples)
        if n_jobs and hasattr(self.extractor, "extract_many"):
            patch_list = self.extractor.extract_many(samples, n_jobs=n_jobs, stack=False)
        else:
            patch_list = [self.extractor.extract_one(s) for s in samples]
        outputs = []
        for patches in patch_list:
            reduced = self.reducer.transform(np.asarray(patches, dtype=np.float32))
            outputs.append(self.detector.score(torch.from_numpy(np.ascontiguousarray(reduced))))
        return outputs

    def memory_bytes(self) -> int:
        return 0 if self.detector is None else self.detector.memory_bytes()


def build_pipeline(config: dict) -> Pipeline:
    """Build a ``Pipeline`` from a dict config.

    Example::

        build_pipeline({
            "feature": "deep",
            "feature_kwargs": {"device": device, "layers": ["layer2", "layer3"]},
            "reducer": "pca",
            "reducer_kwargs": {"n_components": 128},
            "detector": "coreset",
            "detector_kwargs": {"coreset_size": 2000},
        })
    """
    extractor_name = config["feature"]
    extractor = registry.get(registry.EXTRACTORS, extractor_name)(
        **dict(config.get("feature_kwargs", {}))
    )

    reducer_name = config.get("reducer", "none")
    reducer = registry.get(registry.REDUCERS, reducer_name)(
        **dict(config.get("reducer_kwargs", {}))
    )

    detector_name = config["detector"]
    detector_kwargs = dict(config.get("detector_kwargs", {}))
    # Where the memory bank lives. The 1-NN query is the runtime bottleneck for
    # deep features (a ~1 GB float32 bank, 1536-D, ~784 patches per image); on a
    # CPU bank a single corrupted test pass takes minutes. ``None`` keeps the
    # historical behaviour (CPU tensor), so existing callers are unaffected.
    detector_device = config.get("detector_device")

    def detector_factory(features: torch.Tensor):
        if detector_device is not None:
            features = features.to(torch.device(detector_device))
        return registry.get(registry.DETECTORS, detector_name)(features, **detector_kwargs)

    return Pipeline(
        extractor,
        reducer,
        detector_factory,
        name=f"{extractor_name}+{reducer_name}+{detector_name}",
    )
