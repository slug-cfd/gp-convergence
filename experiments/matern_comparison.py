"""Compare SE and Matérn stencils for point-input second derivatives."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "ooa"))
sys.path.insert(0, str(ROOT))

from experiments.convergence_plot_style import (
    COLORS, MARKERS, ORDER_LEGEND, PANEL_SIZE, plot_error_pair, style_grid_axes,
)
from experiments.operator_leading import direct_stencil_l1
from experiments.operator_signed import TAYLOR_TERMS, predicted_l1, slope
from src.ooa.gp_residual import stencil_weights, taylor_residual_moments
from stencil_helper_2D import get_points

FIGURE_NAME = "Pt_to_dxdx_matern_comparison.pdf"
DATA_NAME = "matern_point_comparison.csv"
GRIDS = (32, 64, 128, 256)
TARGET = (0.5, 0.5)
DERIVATIVE = (2, 0)
LENGTH_SCALE = "0.05"

LEFT_SERIES = (("SE", 1, COLORS[0]), ("SE", 2, COLORS[1]),
               ("Matérn 5/2", 1, COLORS[3]), ("Matérn 5/2", 2, COLORS[4]))
RIGHT_SERIES = (("Matérn 5/2", 2, COLORS[4]), ("Matérn 9/2", 2, COLORS[2]),
                ("Matérn 11/2", 2, "#187D84"))


def dxx(field, x, y):
    return field.diff(x, 2)


def compare_grids():
    rows = []
    for kernel, radius, _ in dict.fromkeys((*LEFT_SERIES, *RIGHT_SERIES)):
        offsets = tuple(get_points(1, "blocky_diamond", radius))
        for n in GRIDS:
            h = 1 / (n - 1)
            x = (np.arange(n - 1) + TARGET[0]) * h
            weights = stencil_weights(offsets, TARGET, n - 1, LENGTH_SCALE,
                                      kernel=kernel, output_operator=dxx)
            moments = taylor_residual_moments(offsets, TARGET, h, weights, DERIVATIVE,
                                              terms=TAYLOR_TERMS)
            rows.append({
                "kernel": kernel,
                "radius": radius,
                "N": n,
                "h": float(h),
                "direct_l1": float(direct_stencil_l1(h, offsets, TARGET, DERIVATIVE,
                                                     False, weights, x, x)),
                "predicted_l1": predicted_l1(n, TARGET, moments, cell_average=False),
                "r_00": float(moments[(0, 0)]),
                "r_10": float(moments[(1, 0)]),
            })
    return rows


def plot_results(rows, output_path):
    width, height = PANEL_SIZE
    fig, axes = plt.subplots(1, 2, figsize=(2 * width, height), layout="constrained")
    for ax, series, title in zip(axes, (LEFT_SERIES, RIGHT_SERIES),
                                 ("Squared exponential and Matérn", "Matérn smoothness at radius two")):
        handles = []
        for kernel, radius, color in series:
            selected = [row for row in rows if row["kernel"] == kernel and row["radius"] == radius]
            h = [row["h"] for row in selected]
            predicted = [row["predicted_l1"] for row in selected]
            direct = [row["direct_l1"] for row in selected]
            orders = (slope(h[-3:], predicted[-3:]), slope(h[-3:], direct[-3:]))
            label = fr"{kernel}, $r_{{\rm gp}}={radius}$" if ax is axes[0] else kernel
            handles.append(plot_error_pair(ax, GRIDS, predicted, direct, color, MARKERS[radius-1],
                                           label, orders))
        ax.set_title(title, fontsize=13)
        style_grid_axes(ax, GRIDS, r"Discrete $L^1$ error",
                        handles=handles, title=ORDER_LEGEND)
    fig.savefig(output_path)
    plt.close(fig)


def run_comparison(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = compare_grids()
    with (output_dir / DATA_NAME).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot_results(rows, output_dir / FIGURE_NAME)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run_comparison(args.output_dir)


if __name__ == "__main__":
    main()
