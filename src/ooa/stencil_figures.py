"""Schematic 1D and 2D GP stencils included in the paper."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from stencil_helper_2D import get_points

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
PLOTS_DIR = os.path.join(ROOT, "results")


def _cell_label(k):
    if k == 0:
        return r"$i$"
    sign = "+" if k > 0 else "-"
    return rf"$i{sign}{abs(k)}$"


def draw_1d(path):
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 4.6))
    for ax, r, tag in zip(axes, (1, 2, 3), ("(a)", "(b)", "(c)")):
        for k in range(-r, r + 1):
            face = "#f4c7c3" if k == 0 else "#d6eaf8"
            ax.add_patch(Rectangle((k - 0.5, 0.0), 1.0, 1.0,
                                   facecolor=face, edgecolor="black", lw=1.2, zorder=1))
            ax.text(k, 0.5, _cell_label(k), ha="center", va="center", fontsize=11, zorder=2)
        # Interface locations of the center cell, drawn above the boxes.
        ax.plot([-0.5, 0.5], [1.18, 1.18], linestyle="none", marker="*",
                color="red", markersize=14, zorder=3, clip_on=False)
        ax.set_xlim(-r - 1.1, r + 1.1)
        ax.set_ylim(-0.25, 1.7)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(0.0, 1.15, f"{tag}  $r_{{gp}}={r}$", ha="left", va="bottom", fontsize=13,
                transform=ax.get_yaxis_transform())
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("saved", path)


def draw_2d(stencil, path, panel):
    pts = np.asarray(get_points(1.0, stencil, 2), dtype=float)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    for x, y in pts:
        face = "#f4c7c3" if abs(x) < 1e-12 and abs(y) < 1e-12 else "#d6eaf8"
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1.0, 1.0,
                               facecolor=face, edgecolor="black", lw=1.1))
    ax.plot(0.0, 0.0, marker="*", color="red", markersize=14, zorder=3)
    ax.text(0.03, 0.97, panel, transform=ax.transAxes, va="top", ha="left",
            fontsize=14, fontweight="bold")
    ax.set_xlim(-3.1, 3.1)
    ax.set_ylim(-3.1, 3.1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("saved", path)


def make_stencil_figures(plots_dir=None):
    out = plots_dir or PLOTS_DIR
    os.makedirs(out, exist_ok=True)
    draw_1d(os.path.join(out, "1d_stencil_a.png"))
    panels = [
        ("cross", "2d_stencil_cross.png", "(a)"),
        ("diamond", "2d_stencil_diamond.png", "(b)"),
        ("blocky_diamond", "2d_stencil_blocky_diamond.png", "(c)"),
        ("square", "2d_stencil_square.png", "(d)"),
    ]
    for stencil, name, panel in panels:
        draw_2d(stencil, os.path.join(out, name), panel)


if __name__ == "__main__":
    make_stencil_figures()
