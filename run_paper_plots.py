#!/usr/bin/env python3
"""Regenerate the figures and tables for the paper.

Writes results to results/ by default. Use --output-dir to select another directory.

Operator figures estimate the full signed Taylor residual using a field fitted
to one N=32 input grid. Direct errors are computed independently on the
benchmark grids. Leave-one-out and length-scale plots use signed residual
slopes at fixed physical kernel length. The PDE figures compare a signed
Taylor prediction with RK4 grid solutions at a common final time.

  python run_paper_plots.py
  python run_paper_plots.py --only stencils
  python run_paper_plots.py --only ooa
  python run_paper_plots.py --only pde
  python run_paper_plots.py --only matern
"""
import argparse
import os
import sys
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

ROOT = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(ROOT, "results")
SRC = os.path.join(ROOT, "src")
OOA = os.path.join(SRC, "ooa")
sys.path.insert(0, OOA)
sys.path.insert(0, SRC)

PAPER_FIGURES = [
    "1d_stencil_a.png",
    "2d_stencil_cross.png",
    "2d_stencil_diamond.png",
    "2d_stencil_blocky_diamond.png",
    "2d_stencil_square.png",
    "Pt_to_Pt_2D.pdf",
    "VoleAve_to_pt.pdf",
    "Pt_to_ddy_2D.pdf",
    "VoleAve_to_dxdx.pdf",
    "stencil_Pt_to_ddy_2D.pdf",
    "stencil_VoleAve_to_dx.pdf",
    "stencil_Pt_to_ddx_2D_xface_rgp2.pdf",
    "VoleAve_to_pt_rgp_2.pdf",
    "VoleAve_to_pt_rgp_3.pdf",
    "VoleAve_to_dxdy_rgp_2.pdf",
    "VoleAve_to_dxdy_rgp_3.pdf",
    "VoleAve_to_dxdx_blocky_diamond_rgp3_terms_sweep.pdf",
    "VoleAve_length_scale_tuning.pdf",
    "VoleAve_refinement_paths.pdf",
    "gp_covariance_conditioning.pdf",
    "1d_diffusion_convergence_errors.pdf",
    "2d_heat_convergence_errors.pdf",
    "2d_advection_convergence_errors.pdf",
    "Pt_to_dxdx_matern_comparison.pdf",
]
PAPER_TABLE = "stencil_convergence_table.tex"
EXAMPLE_TABLE = "three_point_example_table.tex"
MATERN_DATA = "matern_point_comparison.csv"


def make_stencils(output_dir):
    from stencil_figures import make_stencil_figures
    make_stencil_figures(output_dir)


def make_ooa(output_dir):
    import ooa_vs_numerical as ooa
    from experiments.paper_operator_checks import (
        plot_conditioning, plot_length_scale_tuning, plot_refinement_paths, write_stencil_table,
    )

    original_output_dir = ooa.PLOTS_DIR
    try:
        ooa.PLOTS_DIR = output_dir
        make_operator_figures(ooa)
        plot_length_scale_tuning(Path(output_dir))
        plot_refinement_paths(Path(output_dir))
        write_stencil_table(Path(output_dir))
        plot_conditioning(Path(output_dir))
    finally:
        ooa.PLOTS_DIR = original_output_dir


def make_operator_figures(ooa):
    make_operator_convergence_figures(ooa)

    # leave-one-out heatmaps on the square stencil
    print("----- heatmap VoleAve_to_pt")
    ooa.plot_heatmap_stencil("VoleAve_to_pt", 0, True, r_gp=2)
    ooa.plot_heatmap_stencil("VoleAve_to_pt", 0, True, r_gp=3)
    print("----- heatmap VoleAve_to_dxdy")
    ooa.plot_heatmap_stencil("VoleAve_to_dxdy", 4, True, r_gp=2)
    ooa.plot_heatmap_stencil("VoleAve_to_dxdy", 4, True, r_gp=3)

    print("----- taylor term sweep")
    ooa.plot_taylor_terms_sweep_dxdx_volavg_rgp3(stencil_type="blocky_diamond")


def make_operator_convergence_figures(ooa):
    # blocky-diamond, r_gp = 1, 2, 3
    for name, conversion, vol_ave in (
        ("Pt_to_Pt_2D", 0, False),
        ("VoleAve_to_pt", 0, True),
        ("Pt_to_ddy_2D", 2, False),
        ("VoleAve_to_dxdx", 3, True),
    ):
        print("-----", name)
        ooa.plot_conversion_vs_rgp(name, conversion, vol_ave, stencil_type="blocky_diamond")

    # four stencil geometries at a corner, r_gp = 3
    print("----- stencil Pt_to_ddy_2D")
    ooa.plot_conversion_vs_stencil("Pt_to_ddy_2D", 2, False, r_gp=3)
    print("----- stencil VoleAve_to_dx")
    ooa.plot_conversion_vs_stencil("VoleAve_to_dx", 1, True, r_gp=3)

    # Pt -> d/dx at an x-interface, r_gp = 2
    print("----- stencil Pt_to_ddx x-face")
    ooa.plot_conversion_vs_stencil_xface_pt_to_dx(r_gp=2)


def make_pde(output_dir):
    from experiments.time.final.pde_time_marching import run_pde_benchmarks

    run_pde_benchmarks(output_dir)


def make_matern(output_dir):
    from experiments.matern_comparison import run_comparison
    run_comparison(output_dir)


def make_example_table(output_dir):
    from experiments.three_point_example import write_example_table
    write_example_table(Path(output_dir))


def main():
    parser = argparse.ArgumentParser(description="Recreate the paper figures.")
    parser.add_argument(
        "--only",
        choices=("stencils", "ooa", "pde", "matern", "tables"),
        help="Run one group. Default is all groups, in that order.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path(PLOTS),
                        help="Directory for regenerated results (default: results/).")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    expected = {
        "stencils": PAPER_FIGURES[:5],
        "ooa": [*PAPER_FIGURES[5:20], PAPER_TABLE],
        "pde": PAPER_FIGURES[20:-1],
        "matern": [*PAPER_FIGURES[-1:], MATERN_DATA],
        "tables": [EXAMPLE_TABLE],
    }
    groups = [args.only] if args.only else expected
    wanted = [name for group in groups for name in expected[group]]
    with tempfile.TemporaryDirectory(prefix="gp-paper-figures-") as staging:
        for name in groups:
            print(f"\n######## {name} ########")
            {"stencils": make_stencils, "ooa": make_ooa, "pde": make_pde,
             "matern": make_matern, "tables": make_example_table}[name](staging)

        missing = [name for name in wanted
                   if not os.path.isfile(os.path.join(staging, name))
                   or os.path.getsize(os.path.join(staging, name)) == 0]
        if missing:
            sys.exit("Missing or empty paper outputs: " + ", ".join(missing))

        for name in wanted:
            shutil.copy2(Path(staging) / name, output_dir / name)
    print(f"Wrote {len(wanted)} results to {output_dir}")


if __name__ == "__main__":
    main()
