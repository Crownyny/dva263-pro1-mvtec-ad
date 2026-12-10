"""Schematic of the evaluated pipeline (report Figure 1).

Draws the flow that the experiment holds constant: a patch grid fed to either a
classical descriptor bank or a frozen WideResNet-50-2 feature bank, one shared
1-NN memory bank with optional compression, and the inference rule that turns
patch distances into an image score and an anomaly map.

The figure deliberately reports no measured results: every quantity it shows is a
design constant defined in Section III of the report, and the caption points there.

Example:
    python -m scripts.make_pipeline_figure
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Palette shared with the EDA figures (results/eda/figures), so the report keeps
# one visual vocabulary: blue for the classical branch, orange for the deep one.
COLOR_CLASSIC = "#257de0"
COLOR_DEEP = "#f47230"
COLOR_NEUTRAL = "#666666"
INK = "#191919"
FILL = "#f7f9fc"

OUT = Path("results/eda/figures/fig_pipeline.png")


def box(ax, x, y, w, h, text, edge=COLOR_NEUTRAL, bold=False, size=7.4):
    """Rounded box with centred text."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.0,rounding_size=1.2",
            linewidth=1.0, edgecolor=edge, facecolor=FILL, zorder=2,
        )
    )
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va="center",
        fontsize=size, color=INK, zorder=3,
        fontweight="bold" if bold else "normal", linespacing=1.25,
    )


def arrow(ax, x0, y0, x1, y1, color=COLOR_NEUTRAL, dashed=False, lw=0.9, head=True):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>" if head else "-",
            mutation_scale=8, linewidth=lw, color=color, zorder=1,
            linestyle="--" if dashed else "-", shrinkA=0.0, shrinkB=0.0,
        )
    )


def main() -> int:
    fig, ax = plt.subplots(figsize=(7.4, 2.62))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---------------- training path (top) ----------------
    box(ax, 1, 70, 13, 16, "Normal\ntraining images\n(80%)")
    box(ax, 16.5, 70, 13, 16, "Patch grid\n28$\\times$28 px\nstride 14 px")

    # the two representations, in their series colours
    box(ax, 32.5, 75, 22, 16,
        "Classical 112-D\nLBP$\\cdot$GLCM$\\cdot$HOG\nGabor$\\cdot$HSV",
        edge=COLOR_CLASSIC)
    box(ax, 32.5, 55.5, 22, 16,
        "Deep 1536-D\nfrozen WRN-50-2\nlayer2+3, $3\\times3$ pool",
        edge=COLOR_DEEP)

    box(ax, 59, 70, 15, 16, "Standardise\n(train normals\nonly)")
    box(ax, 79, 69, 20, 18, "", bold=True, size=6.9)
    ax.text(89.0, 82.0, "Memory bank $M$ (1-NN)", fontsize=7.2, color=INK,
            ha="center", va="center", fontweight="bold", zorder=3)
    ax.text(89.0, 75.0, "PCA 128/64\nor k-center coreset", fontsize=6.9, color=INK,
            ha="center", va="center", linespacing=1.25, zorder=3)

    arrow(ax, 14.2, 78, 16.2, 78)
    arrow(ax, 29.7, 78, 32.2, 85)
    arrow(ax, 29.7, 78, 32.2, 62)
    arrow(ax, 54.7, 85, 58.8, 80)
    arrow(ax, 54.7, 62, 58.8, 74)
    arrow(ax, 74.2, 78, 78.8, 78)

    # ---------------- inference path (bottom) ----------------
    box(ax, 1, 10, 12, 16, "Test image")
    box(ax, 15, 10, 13, 16, "Same patch grid\nstandardise\n(train stats)", size=6.9)
    box(ax, 30, 10, 20, 16,
        "patch score\n$s(p)=\\min_m \\Vert p-m\\Vert_2$")
    box(ax, 52, 10, 19, 16,
        "image score\n$S(I)=\\max_p s(p)$")
    box(ax, 73, 10, 13.5, 16,
        "threshold $\\tau$\np95 of normal\nvalidation", size=6.9)
    box(ax, 88.5, 10, 10.5, 16, "flag,\nanomaly map", size=6.9)

    arrow(ax, 13.2, 18, 14.8, 18)
    arrow(ax, 28.2, 18, 29.8, 18)
    arrow(ax, 50.2, 18, 51.8, 18)
    arrow(ax, 71.2, 18, 72.8, 18)
    arrow(ax, 86.7, 18, 88.3, 18)

    # the bank is queried by every test patch: elbow from the bank into the
    # patch-score box, routed in the band between the two lanes
    elbow_y = 38.0
    arrow(ax, 89.0, 68.8, 89.0, elbow_y, head=False)
    arrow(ax, 89.0, elbow_y, 40.0, elbow_y, head=False)
    arrow(ax, 40.0, elbow_y, 40.0, 26.3)
    ax.text(64.5, elbow_y + 2.6, "nearest neighbour in $M$", fontsize=6.6,
            color=COLOR_NEUTRAL, ha="center", va="bottom", style="italic")

    # ---------------- lane labels ----------------
    ax.text(0.8, 96.0, "training (normal images only)", fontsize=7.6,
            color=COLOR_NEUTRAL, style="italic", ha="left", va="center")
    ax.text(0.8, 2.5, "inference", fontsize=7.6, color=COLOR_NEUTRAL,
            style="italic", ha="left", va="center")
    ax.plot([1, 99], [48.0, 48.0], color="#e6e6e6", linewidth=0.7, zorder=0)

    fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
