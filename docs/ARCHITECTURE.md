# Architecture — Ports & Adapters (A/B/C now, D/E as add-ons)

> Design doc for making the pipeline extensible: implement framings **A (representation), B (accuracy–robustness–cost), C (efficiency)** now, and add **D (cross-category / domain adaptation)** and **E (two-stage router)** later as plug-in adapters without rewriting the core. Companion to `docs/PROBLEM_FRAMING.md` and `docs/PROJECT_STATUS.md`.

## Why a refactor at all

Today `src/evaluate.py:evaluate_category()` builds Classic + Deep + PCA in one monolithic function, and runners call it directly. That hard-codes the three branches and blocks D/E without copy-paste. The detectors (`KNNBank`, `MahalanobisDetector`, `StaticTemplateDetector`, `GlobalAnomalyDetector`) already share a duck-typed interface (`score(...)`, `memory_bytes()`), so the detector seam is nearly free; the real work is decoupling the extractor and the evaluation orchestration.

## Pattern: ports (interfaces) + adapters + registry

```
        ┌──────────────┐   ┌──────────┐   ┌───────────┐   ┌─────────────┐
image → │  Extractor   │→ │ Reducer  │→ │ Detector  │→  │   Metrics   │
        │ (features)   │   │(PCA/SRP) │   │(KNN/…)    │   │ AUROC/AUPRO │
        └──────────────┘   └──────────┘   └───────────┘   └─────────────┘
              ↑                 ↑               ↑
        A / D add           C adds          B / E reuse
        backbones           compression     the same detectors
```

A `Protocol` (evaluation mode) wraps a built pipeline:
- **PerCategoryProtocol** → current A/B/C.
- **LeaveOneCategoryOutProtocol** → D.
- **RoutedProtocol** → E.

### Ports (typing.Protocol)

```python
# src/ports.py
from typing import Protocol, Tuple
import numpy as np

class FeatureExtractor(Protocol):
    def fit(self, normal_images) -> None: ...
    def extract(self, image) -> np.ndarray: ...          # patches (N, D) or global (D,)

class Reducer(Protocol):
    def fit(self, train_patches: np.ndarray) -> None: ...
    def transform(self, patches: np.ndarray) -> np.ndarray: ...

class Detector(Protocol):
    def fit(self, normal_patches: np.ndarray) -> None: ...
    def score(self, patches: np.ndarray) -> Tuple[float, np.ndarray]:  # (image, map)
        ...
    def memory_bytes(self) -> int: ...

class CategoryRouter(Protocol):
    def fit(self, images_by_category: dict) -> None: ...
    def predict(self, image) -> str: ...

class Protocol_(Protocol):  # evaluation mode
    def run(self, pipeline_factory, dataset, metrics) -> dict: ...
```

### Current → port mapping

| Port | Existing code | Action |
|---|---|---|
| `FeatureExtractor` | `DeepFeatureExtractor` (class), `extract_classic_patch_descriptors` (function) | wrap classic in `ClassicalExtractor`; add thin `extract()` around `forward()` |
| `Reducer` | `fit_pca_reducer` (function) | wrap in `PCAReducer` (+ optional `SRPReducer`) |
| `Detector` | `KNNBank`, `MahalanobisDetector`, `StaticTemplateDetector`, `GlobalAnomalyDetector` | adapt `.score` to return `(image, map)` uniformly |
| `CategoryRouter` | — | new (`src/routers.py`) for E |
| `Protocol_` | `evaluate_category` (monolithic) | split into `build_pipeline(config)` + `run_protocol(...)` |

### Composition root

```python
# src/pipeline.py
def build_pipeline(config) -> Pipeline:
    extractor = EXTRACTORS[config["feature"]](**config.get("feature_kwargs", {}))
    reducer   = REDUCERS[config.get("reducer", "none")](**config.get("reducer_kwargs", {}))
    detector  = DETECTORS[config["detector"]](**config.get("detector_kwargs", {}))
    return Pipeline(extractor, reducer, detector)
```

```python
# src/registry.py  (lazy factories avoid importing torch at import-time)
EXTRACTORS = {"classic": ..., "deep": ..., }          # D adds "dinov2", "clip"
REDUCERS   = {"none": ..., "pca": ..., }              # C may add "srp"
DETECTORS  = {"knn": ..., "coreset": ..., "mahalanobis": ..., "ocsvm": ..., "iforest": ..., "static": ...}
ROUTERS    = {}                                        # E adds "linear", "knn"
PROTOCOLS  = {"per_category": ...}                    # D adds "leave_one_category_out"; E adds "routed"
```

## How D and E become add-ons (no core edits)

> **Professor recommendations mapping:** **E = professor recommendation R6** (two-stage router). The clustering analysis (**professor recommendation R4**) and feature-selection analysis (**professor recommendation R5**) plug in as post-hoc analysis/reducer steps without touching the core. **D is not a professor recommendation** — it is an optional extension from our own framing (`docs/PROBLEM_FRAMING.md` §11).

**D — cross-category / domain adaptation** (`run_cross_category.py`):
```python
protocol = PROTOCOLS["leave_one_category_out"](held_out="bottle")
result = protocol.run(lambda: build_pipeline(cfg), dataset, metrics)
```
- Trains the detector on pooled normal images of the other categories, evaluates on the held-out one.
- Optional generalist backbone: register `"dinov2"` / `"clip"` in `EXTRACTORS`; nothing else changes.
- Optionally a feature adapter (e.g. CORAL) registers as a `Reducer`-like transform.

**E — two-stage router** (`run_two_stage.py`):
```python
router = ROUTERS["linear"].fit(normal_images_by_category)       # category labels only
detectors = {cat: build_pipeline(cfg) for cat in categories}    # reuse existing
result = PROTOCOLS["routed"](router, detectors).run(dataset, metrics)
```
- Adds a router + a routing protocol; per-category detectors are unchanged.
- Router uses **category labels** (metadata), not defect labels → no one-class leakage, but must be justified and the protocol change disclosed.
- Routed scores are **calibrated per category** with a z-score fitted on a held-out normal split (`--calib-ratio`, default 0.2). Pooling raw scores from different banks compares incommensurable scales; without calibration the pooled AUROC is not interpretable even with a perfect router. Calibration sees normal training images only.

## Refactor plan (branch `refactor/pipeline-ports`)

| Step | Change | Effort | Compute | Risk |
|---|---|---|---|---|
| 1 | `src/ports.py` + `src/registry.py` (lazy) | 0.5–1 d | — | low |
| 2 | `ClassicalExtractor` wrapper; `extract()` on deep extractor | 0.5 d | — | low |
| 3 | Split `evaluate_category` → `build_pipeline` + `run_protocol` | 1–2 d | — | medium |
| 4 | Point `run_experiments.py` / `run_phase3.py` at registry | 0.5–1 d | — | low |
| 5 | **Regression check**: carpet+bottle numbers unchanged | 0.5 d | small | — |

**Total: ~3–4 days, no new compute.** D then ≈ +2–5 days (pooled vs generalist); E ≈ +3–5 days.

## Guardrails

- **Behavior-preserving:** the refactor must reproduce the current numbers on `carpet` and `bottle` before merging (smoke test + compare `metrics_summary.json`).
- **No leakage:** reducers/coreset/threshold fit on normal train only; router uses category labels only.
- **Declare protocol changes:** E (category known) and D (pooled training) change assumptions — state them in the report.
- **Fail loud:** unknown registry keys raise, not silently default.

## Risks / caveats

- `evaluate_category` is large; splitting it is the only medium-risk step → isolate in its own commit with the regression check.
- `Detector.score` signatures differ (`patches` vs `image` vs `features`); adapters must normalize to `(image_score, map)`.
- D's outcome is uncertain (generalization may be weak) — acceptable as a documented extension, not a headline result.
- E changes the MVTec benchmark protocol — keep it an extension, never the main benchmark.

## Implementation status

| Piece | File | Status |
|---|---|---|
| Ports (Protocols) | `src/ports.py` | ✅ implemented |
| Adapters (classic, deep, PCA, standardize, coreset) | `src/adapters.py` | ✅ implemented, unit-verified vs originals |
| Registry (lazy factories, fail-loud) | `src/registry.py` | ✅ implemented |
| `Pipeline` + `build_pipeline` | `src/pipeline.py` | ✅ implemented |
| Single-category runner over the seams | `run_pipeline.py` | ✅ exact regression on `carpet` (classic 0.7829, deep 0.9992) |
| Category router (E / R6) | `src/routers.py` | ✅ `NearestCentroidRouter` |
| Leave-one-category-out (D) | `run_cross_category.py` | ✅ runs; weak generalization (bottle held-out AUROC 0.26) — extension |
| Two-stage router→detector (E / R6) | `run_two_stage.py` | ✅ router 1.000, pooled AUROC 0.930→0.971 after per-category calibration (5 cats) — extension |
| `evaluate_category` rewiring to `build_pipeline` | `src/evaluate.py` | ⏳ not done (kept intact to avoid regressions) |

> The legacy `evaluate_category` path is deliberately left untouched. The new runner/add-ons are additive; rewiring the legacy path is a separate, regression-gated step.
