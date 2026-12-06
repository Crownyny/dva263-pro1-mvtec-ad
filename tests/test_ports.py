"""Standalone verification for the pipeline ports/adapters (no pytest needed).

Run: python tests/verify_ports.py

Checks that the adapters are behaviour-preserving wrappers of the existing
functions/classes, and that ``build_pipeline`` composes them correctly.
"""
import os
import sys

# Allow running as a standalone script from any CWD: put the repo root on the path.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from src.adapters import ClassicalExtractor, CoresetKNN, PCAReducer
from src.classic_features import extract_classic_patch_descriptors
from src.memory_bank import fit_pca_reducer
from src.pipeline import build_pipeline
from src import registry


def _synthetic_sample(seed: int = 0, size: int = 64):
    rng = np.random.RandomState(seed)
    rgb = rng.randint(0, 256, (size, size, 3), dtype=np.uint8)
    gray = rgb.mean(axis=2).astype(np.uint8)
    return {"classic_gray": gray, "classic_rgb": rgb}


def test_classical_adapter_matches_function():
    s = _synthetic_sample(0)
    a = ClassicalExtractor().extract_one(s)
    b = extract_classic_patch_descriptors(s["classic_gray"], rgb_img=s["classic_rgb"])
    assert a.shape == b.shape and np.allclose(a, b), "ClassicalExtractor != function"
    print(f"  [ok] ClassicalExtractor matches function {a.shape}")


def test_pca_adapter_matches_function():
    X = np.random.RandomState(1).rand(300, 16).astype(np.float32)
    r = PCAReducer(n_components=8, max_fit_samples=100, random_state=42)
    got = r.fit_transform(X)
    _, ref = fit_pca_reducer(X, n_components=8, max_fit_samples=100, random_state=42)
    assert got.shape == ref.shape and np.allclose(got, ref, atol=1e-5), "PCAReducer != fit_pca_reducer"
    assert np.allclose(r.transform(X), ref, atol=1e-5), "PCAReducer.transform mismatch"
    print(f"  [ok] PCAReducer matches fit_pca_reducer {got.shape}")


def test_coreset_detector_contract():
    X = torch.rand(200, 16)
    det = CoresetKNN(X, coreset_size=10, max_candidates=10000, seed=42)
    score, patches = det.score(X[:5])
    assert isinstance(score, float) and np.asarray(patches).shape[0] == 5
    assert det.memory_bytes() > 0
    print(f"  [ok] CoresetKNN score={score:.3f}, memory_bytes={det.memory_bytes()}")


def test_build_pipeline_and_fit():
    pipe = build_pipeline({"feature": "classic", "reducer": "none", "detector": "knn"})
    samples = [_synthetic_sample(i) for i in range(3)]
    pipe.fit(samples)
    score, patches = pipe.score(samples[0])
    assert isinstance(score, float) and pipe.memory_bytes() > 0
    print(f"  [ok] build_pipeline(classic+knn) fitted; score={score:.3f}")


def test_registry_fails_loud():
    try:
        registry.get(registry.EXTRACTORS, "does_not_exist")
    except KeyError:
        print("  [ok] unknown component raises KeyError")
    else:
        raise AssertionError("unknown component did not raise")


def main():
    print("Verifying pipeline ports/adapters ...")
    test_classical_adapter_matches_function()
    test_pca_adapter_matches_function()
    test_coreset_detector_contract()
    test_build_pipeline_and_fit()
    test_registry_fails_loud()
    print("ALL PORT CHECKS PASSED")


if __name__ == "__main__":
    main()
