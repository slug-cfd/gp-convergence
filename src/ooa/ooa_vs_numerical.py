"""Plot the signed-residual stencil benchmarks from the paper."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PLOTS_DIR = ROOT / "results"
CORNER_GRIDS = (16, 32, 64, 128, 256)
STENCILS = ("cross", "diamond", "blocky_diamond", "square")


def _save(path):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    dest = os.path.join(PLOTS_DIR, os.path.basename(path))
    plt.savefig(dest)
    print("saved", dest)


def plot_conversion_vs_rgp(name, conversion_num, vol_ave, stencil_type="blocky_diamond"):
    """Compare signed Taylor predictions and direct errors across stencil radii."""
    from experiments.operator_signed import plot_operator_convergence
    grids = CORNER_GRIDS[1:]
    series = [(fr'$r_{{\rm gp}}={r}$', stencil_type, r) for r in (1, 2, 3)]
    fig = plot_operator_convergence(grids, series, conversion_num, vol_ave, (0.5, 0.5), '0.05')
    _save(name + '.pdf')
    plt.close(fig)


def plot_conversion_vs_stencil(name, conversion_num, vol_ave, r_gp=2):
    """Compare signed Taylor predictions and direct errors across corner stencils."""
    from experiments.operator_signed import plot_operator_convergence
    series = [(stencil.replace('_', ' '), stencil, r_gp) for stencil in STENCILS]
    fig = plot_operator_convergence(CORNER_GRIDS, series, conversion_num, vol_ave,
                                    (0.5, 0.5), '0.05', compare_stencils=True)
    _save('stencil_' + name + '.pdf')
    plt.close(fig)


def plot_conversion_vs_stencil_xface_pt_to_dx(r_gp=2):
    """Compare signed Taylor predictions and direct errors at the x-face."""
    from experiments.operator_signed import plot_operator_convergence
    name = 'Pt_to_ddx_2D'
    series = [(stencil.replace('_', ' '), stencil, r_gp) for stencil in STENCILS]
    fig = plot_operator_convergence(CORNER_GRIDS, series, 1, False,
                                    (0.5, 0.0), '0.05', compare_stencils=True)
    _save(f'stencil_{name}_xface_rgp{r_gp}.pdf')
    plt.close(fig)


def plot_heatmap_stencil(name, conversion_num, vol_ave, r_gp=2, stencil_type='square'):
    """Show how removing each stencil point changes the signed residual slope."""
    from experiments.operator_signed import DERIVATIVES, operator_errors
    from stencil_helper_2D import get_points

    points = tuple(map(tuple, get_points(1, stencil_type, r_gp)))

    def signed_order(offsets):
        args = (offsets, (0.5, 0.5), DERIVATIVES[conversion_num], vol_ave, '0.05')
        coarse, _ = operator_errors(65, *args, measure=False)
        fine, _ = operator_errors(129, *args, measure=False)
        return np.log2(coarse/fine)

    p_eff_full = signed_order(points)
    leave_one_out_peff = [signed_order(points[:i] + points[i+1:]) for i in range(len(points))]

    # Calculate differences
    differences = np.array([p_eff_full - loo for loo in leave_one_out_peff])

    # Reshape to (2*r_gp+1) x (2*r_gp+1) grid
    diff_grid = differences.reshape(2*r_gp + 1, 2*r_gp + 1)

    # Create the heatmap
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))

    # Log color scaling on absolute magnitude (simple log scale)
    from matplotlib.colors import LogNorm
    abs_grid = np.abs(diff_grid)
    # guard against zeros in LogNorm
    positive_mask = abs_grid > 0
    vmin = float(np.min(abs_grid[positive_mask])) if np.any(positive_mask) else 1e-12
    vmax = float(np.max(abs_grid)) if np.max(abs_grid) > 0 else 1.0

    # Create heatmap
    norm = LogNorm(vmin=vmin, vmax=vmax)
    im = ax.imshow(abs_grid, cmap='viridis', norm=norm,
                   interpolation='nearest', origin='lower')

    # Add colorbar (magnitude of change in effective order under leave-one-out)
    cbar = plt.colorbar(
        im,
        ax=ax,
        label=r"$|p_{\mathrm{eff}}^{\mathrm{full}} - p_{\mathrm{eff}}^{\mathrm{reduced}}|$ (signed residual)",
    )
    cbar.ax.tick_params(labelsize=11)
    cbar.ax.yaxis.label.set_fontsize(12)

    # Add grid lines
    ax.set_xticks(np.arange(-0.5, 2*r_gp + 1, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2*r_gp + 1, 1), minor=True)
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)

    # Set major ticks
    ax.set_xticks(np.arange(2*r_gp + 1))
    ax.set_yticks(np.arange(2*r_gp + 1))
    ax.set_xticklabels(np.arange(-r_gp, r_gp + 1))  # -2 to 2 for r_gp=2
    ax.set_yticklabels(np.arange(-r_gp, r_gp + 1))
    ax.tick_params(axis='both', which='major', labelsize=11)

    # Add value annotations on each cell
    for i in range(2*r_gp + 1):
        for j in range(2*r_gp + 1):
            ax.text(
                j, i, f'{abs_grid[i, j]:.2e}',
                ha="center", va="center", color="black", fontsize=10,
                bbox=dict(facecolor="white", alpha=0.5, edgecolor="none", boxstyle="square,pad=0.1")
            )

    ax.set_xlabel(r"Relative stencil column index $j$", fontsize=12)
    ax.set_ylabel(r"Relative stencil row index $i$", fontsize=12)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((r_gp - 0.5, r_gp - 0.5), 1, 1, fill=False,
                           edgecolor="red", linewidth=2))
    ax.plot(r_gp + 0.5, r_gp + 0.5, "*", color="red", markersize=14)
    fig.tight_layout()

    fname = f"{name}_rgp_{r_gp}.pdf"
    _save(fname)
    plt.close(fig)


def plot_taylor_terms_sweep_dxdx_volavg_rgp3(stencil_type="blocky_diamond", terms_list=None):
    """Plot the absolute error in the predicted slope as Taylor terms are added."""
    from experiments.operator_signed import FIT_DEGREE, operator_errors, slope
    from stencil_helper_2D import get_points

    offsets = tuple(map(tuple, get_points(1, stencil_type, 3)))
    target, derivative, ell = (0.5, 0.5), (2, 0), '0.05'
    degrees = (sorted({int(terms) - 1 for terms in terms_list}) if terms_list is not None
               else [*range(1, 11), 12, 16, 20, 23, 29, 2 * FIT_DEGREE])
    grids = (64, 128, 256)
    spacings = [1/(n-1) for n in grids]
    args = (offsets, target, derivative, True, ell)
    p_direct = slope(spacings, [operator_errors(n, *args)[1] for n in grids])
    p_signed = []
    for degree in degrees:
        predicted = [operator_errors(n, *args, terms=degree+1, measure=False)[0] for n in grids]
        p_signed.append(slope(spacings, predicted))
    fig, ax = plt.subplots(figsize=(6.2, 4.4), layout='constrained')
    slope_error = np.abs(np.asarray(p_signed) - p_direct)
    ax.semilogy(degrees, slope_error, 'o-', color='#2579BC', nonpositive='mask')
    ax.set(xlabel='Maximum retained Taylor degree $k$',
           ylabel=r'Absolute slope error $|p_{\mathrm{eff}}(k)-p_{\mathrm{direct}}|$')
    ax.grid(True, which='major', color='#dde2e8', linewidth=0.65)
    print(f'Slope error versus degree, direct p={p_direct:.12f}:',
          list(zip(degrees, slope_error)))
    _save(f'VoleAve_to_dxdx_{stencil_type}_rgp3_terms_sweep.pdf')
    plt.close(fig)
