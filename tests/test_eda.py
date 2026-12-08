"""Checks for the Phase 1 EDA script on a tiny synthetic MVTec-like dataset."""
import json
import sys

import numpy as np
import torch

from scripts import run_eda


def _run(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["run_eda", *argv])
    run_eda.main()


def test_counts_sizes_and_outputs(synthetic_mvtec, tmp_path, monkeypatch):
    out = tmp_path / "eda"
    _run(monkeypatch, ["--dataset-root", str(synthetic_mvtec), "--categories", "carpet", "bottle",
                       "--output-dir", str(out), "--no-projections"])
    summary = json.loads((out / "eda_summary.json").read_text())
    counts = {r["category"]: r for r in summary["counts"]}
    # fixture: 8 train, 4 good test, 2 defect types x 3 images, all with masks
    assert counts["carpet"]["train_normal"] == 8
    assert counts["carpet"]["test_normal"] == 4
    assert counts["carpet"]["test_anomalous"] == 6
    assert counts["bottle"]["defect_types"] == {"hole": 3, "scratch": 3}
    assert counts["bottle"]["masks_missing"] == 0
    assert summary["categories"] == ["carpet", "bottle"]  # textures first
    bins = summary["size_bins"]
    assert len(bins["edges"]) == 2 and bins["edges"][0] <= bins["edges"][1]
    assert sum(bins["counts"].values()) == 12
    for name in ("counts.csv", "defect_sizes.csv", "size_bins.json", "eda_summary.md",
                 "figures/fig_counts.png", "figures/fig_defect_sizes.png", "figures/fig_examples.png"):
        assert (out / name).exists(), name
    groups = summary["characterization_group_means"]
    # synthetic objects are non-stationary and aligned, textures are not
    assert groups["object"]["stationarity_cv"] > groups["texture"]["stationarity_cv"]


def test_window_mask_fraction_matches_brute_force():
    rng = np.random.RandomState(0)
    mask = (rng.rand(56, 56) > 0.7).astype(np.float32)
    fast = run_eda.window_mask_fraction(mask, window=28, stride=14)
    slow = [mask[y:y + 28, x:x + 28].mean() for y in range(0, 29, 14) for x in range(0, 29, 14)]
    assert np.allclose(fast, slow)


def test_classic_projection(synthetic_mvtec, tmp_path, monkeypatch):
    out = tmp_path / "eda"
    _run(monkeypatch, ["--dataset-root", str(synthetic_mvtec), "--categories", "bottle",
                       "--projection-categories", "bottle", "--output-dir", str(out),
                       "--max-train-images", "3", "--no-figures"])
    proj = json.loads((out / "projection_stats_classic.json").read_text())[0]
    assert proj["feature_dim"] > 0 and proj["n_defect_patches"] > 0
    assert 0.0 <= proj["patch_1nn_auroc"] <= 1.0


def test_deep_projection_path_with_stub_extractor(synthetic_mvtec, tmp_path, monkeypatch):
    """Exercise the deep branch without downloading WideResNet weights."""

    class StubExtractor(torch.nn.Module):
        def __init__(self, device, layers=("layer2",), scales=(1.0,)):
            super().__init__()

        def forward(self, x):
            # 28 x 28 grid of 8-D features derived from local image means
            pooled = torch.nn.functional.adaptive_avg_pool2d(x, 28)  # (B, 3, 28, 28)
            feats = torch.cat([pooled, pooled ** 2, pooled[:, :2]], dim=1)  # (B, 8, 28, 28)
            return feats.flatten(2).transpose(1, 2)

    import src.deep_features as deep_features

    monkeypatch.setattr(deep_features, "DeepFeatureExtractor", StubExtractor)
    out = tmp_path / "eda"
    _run(monkeypatch, ["--dataset-root", str(synthetic_mvtec), "--categories", "carpet",
                       "--projection-categories", "carpet", "--feature", "deep", "--output-dir", str(out),
                       "--max-train-images", "3", "--no-figures"])
    proj = json.loads((out / "projection_stats_deep.json").read_text())[0]
    assert proj["feature_dim"] == 8
    assert proj["n_test_normal_patches"] == 4 * 28 * 28
