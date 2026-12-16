"""Length-scale tuning, refinement, conditioning, and stencil comparisons."""

import matplotlib.pyplot as plt
import gmpy2 as gmp
import numpy as np

from src.ooa.gp_residual import covariance_system
from src.ooa.quad_weights import inverse
from stencil_helper_2D import get_points
from .convergence_plot_style import (
    COLORS, LINE_WIDTH, MARKERS, ORDER_LEGEND, PANEL_SIZE, plot_error_pair, style_grid_axes,
)
from .operator_leading import DERIVATIVES
from .operator_signed import STENCIL_STYLES, operator_errors, slope


TUNING_FIGURE = 'VoleAve_length_scale_tuning.pdf'
REFINEMENT_FIGURE = 'VoleAve_refinement_paths.pdf'
CONDITIONING_FIGURE = 'gp_covariance_conditioning.pdf'
STENCIL_TABLE = 'stencil_convergence_table.tex'
TABLE_GRIDS = (64, 128, 256)
TARGETS = ((0., 0.), (0.5, 0.), (0.5, 0.5))
OPERATIONS = (r'f', r'\partial_x f', r'\partial_y f', r'\partial_{xx} f',
              r'\partial_{xy} f', r'\partial_{yy} f')
AVERAGE_TARGETS = ((r'VA $\rightarrow$ Pt', (0, 0)), (r'VA $\rightarrow\partial_{xx}$', (2, 0)))
PAIR_SIZE = (10.4, 3.8)


def fitted_orders(grids, predicted, direct):
    h = 1 / (np.asarray(grids) - 1)
    return slope(h, predicted), slope(h, direct)


def plot_length_scale_tuning(output_dir):
    grids = (256, 511)
    lengths = np.logspace(-1, np.log10(1024), 25) / grids[0]
    ratios = lengths * (grids[0] - 1)
    offsets = tuple(map(tuple, get_points(1, 'blocky_diamond', 2)))
    fig, axes = plt.subplots(1, 2, figsize=PAIR_SIZE, sharex=True, layout='constrained')
    order_color = COLORS[1]
    error_color = '#b62e37'
    for ax, (title, derivative) in zip(axes, AVERAGE_TARGETS):
        predicted, direct, orders = [], [], []
        for length in lengths:
            args = (offsets, (0.5, 0.5), derivative, True, float(length))
            coarse, measured = operator_errors(grids[0], *args)
            fine, _ = operator_errors(grids[1], *args, measure=False)
            predicted.append(coarse)
            direct.append(measured)
            orders.append(np.log2(coarse / fine))

        steepest = np.nanargmax(orders)
        selected = np.nanargmin(predicted)
        print(title, flush=True)
        for label, idx in (('Minimum predicted error', selected),
                           ('Minimum direct error', np.nanargmin(direct)),
                           ('Maximum predicted order', steepest)):
            print(f'{label}: ell/h={ratios[idx]:.6g}, order={orders[idx]:.6g}, '
                  f'predicted L1={predicted[idx]:.8e}, direct L1={direct[idx]:.8e}', flush=True)

        ax.set_title(title, fontsize=15)
        ax.set_xlabel(r'$\ell/h$', fontsize=13)
        ax.set_ylabel('Effective order', color=order_color, fontsize=13)
        ax.tick_params(axis='y', labelcolor=order_color)
        order_line, = ax.semilogx(ratios, orders, color=order_color, lw=2, label='Predicted order')
        ax.axvline(ratios[steepest], color=order_color, linestyle=':', alpha=.8)
        ax.grid(True, which='major', color='0.85', linewidth=.6)

        error_ax = ax.twinx()
        error_ax.set_ylabel(r'Discrete $L^1$ error', color=error_color, fontsize=13)
        error_ax.tick_params(axis='y', labelcolor=error_color)
        error_line, = error_ax.loglog(ratios, predicted, color=error_color, lw=2,
                                      label='Predicted error')
        direct_markers, = error_ax.plot(ratios, direct, 's', color=error_color, mfc='white',
                                        mew=1.1, ms=4.5, label='Direct error')
        error_ax.axvline(ratios[selected], color=error_color, linestyle=':', alpha=.8)

    fig.legend(handles=(order_line, error_line, direct_markers), loc='outside lower center',
               ncols=3, frameon=False, fontsize=12)
    fig.savefig(output_dir / TUNING_FIGURE)
    plt.close(fig)


def plot_refinement_paths(output_dir):
    grids = (32, *TABLE_GRIDS, 512, 1024)
    offsets = tuple(map(tuple, get_points(1, 'blocky_diamond', 1)))
    fig, axes = plt.subplots(1, 2, figsize=PAIR_SIZE, sharex=True, layout='constrained')
    paths = ((r'Fixed $\ell=0.05$', None), (r'Fixed $\ell/h=1.55$', '1.55'))
    for ax, (title, derivative), legend_loc in zip(axes, AVERAGE_TARGETS, ('lower left', 'upper left')):
        handles = []
        for index, (label, ratio) in enumerate(paths):
            predicted, direct = zip(*(operator_errors(n, offsets, (0.5, 0.5), derivative, True,
                                                       '0.05', ell_over_h=ratio) for n in grids))
            orders = fitted_orders(grids[-3:], predicted[-3:], direct[-3:])
            print(f'{title}, {label}: predicted/direct orders {orders}, errors {direct}', flush=True)
            handles.append(plot_error_pair(ax, grids, predicted, direct, COLORS[index],
                                           MARKERS[index], label, orders))
        ax.set_title(title, fontsize=15)
        ax.margins(y=.10)
        style_grid_axes(ax, grids, r'Discrete $L^1$ error', handles=handles, title=ORDER_LEGEND,
                        legend_loc=legend_loc)
    fig.savefig(output_dir / REFINEMENT_FIGURE)
    plt.close(fig)


def plot_conditioning(output_dir):
    """Compute condition numbers of the same covariance matrices used in the solves."""
    width, height = PANEL_SIZE
    fig, axes = plt.subplots(1, 2, figsize=(2 * width, height), sharey=True,
                             layout='constrained')
    ratios = np.unique(np.r_[np.geomspace(0.1, 2048, 27), 1.55, 12.75, 69])
    for ax, average in zip(axes, (False, True)):
        series = [('SE', radius, color, None) for radius, color in zip(range(1, 4), COLORS)]
        if not average:
            series.extend((('Matérn 5/2', 2, COLORS[4], 5), ('Matérn 9/2', 2, COLORS[2], 9)))
        for kernel, radius, color, twice_nu in series:
            offsets = tuple(map(tuple, get_points(1, 'blocky_diamond', radius)))
            values = []
            # This diagnostic extends beyond the condition numbers resolvable in binary128.
            with gmp.context(precision=512):
                for ratio in ratios:
                    length = gmp.mpfr(str(ratio))
                    matrix, _ = covariance_system(offsets, (0.5, 0.5), length, (0, 0), average, kernel)
                    largest = np.linalg.eigvalsh(np.asarray(matrix, dtype=float))[-1]
                    inverse_largest = np.linalg.eigvalsh(np.asarray(inverse(matrix), dtype=float))[-1]
                    values.append(largest * inverse_largest)
            label = fr'{kernel}, $r_{{\rm gp}}={radius}$'
            ax.loglog(ratios, values, '-' if twice_nu is None else '--',
                      color=color, lw=LINE_WIDTH, label=label)
            sizes = [f'{values[np.searchsorted(ratios, ratio)]:.3e}' for ratio in (1.55, 12.75, 69)]
            print(f'{label}, cell averages={average}: κ2 at 1.55, 12.75, 69 = {", ".join(sizes)}',
                  flush=True)
        ax.axhline(2.0**53, color='0.4', linestyle=':', label='Double precision $1/u$')
        ax.set_title('Cell-average inputs' if average else 'Point inputs')
        ax.set_xlabel(r'Kernel length to grid spacing $\ell/h$', fontsize=13)
        ax.tick_params(labelsize=12)
        ax.grid(True, which='major', color='0.85', linewidth=0.6)
        ax.legend(loc='upper left', fontsize=11)
    axes[0].set_ylabel(r'Covariance condition number $\kappa_2(\mathbf{C})$', fontsize=13)
    axes[0].set_yticks([10.0**power for power in range(0, 71, 10)])
    fig.savefig(output_dir / CONDITIONING_FIGURE)
    plt.close(fig)


def write_stencil_table(output_dir):
    rows = []
    for stencil in STENCIL_STYLES:
        if rows:
            rows.append(r'\midrule')
        offsets = tuple(map(tuple, get_points(1, stencil, 2)))
        for index, (operation, derivative) in enumerate(zip(OPERATIONS, DERIVATIVES)):
            name = stencil.replace('_', '--').capitalize() if index == 0 else ''
            cells = [name, f'${operation}$']
            for target in TARGETS:
                if index == 0 and target == TARGETS[0]:
                    cells.append(r'\multicolumn{3}{c}{Exact}')
                    continue
                predicted, direct = zip(*(operator_errors(n, offsets, target, derivative, False,
                                                           '0.05') for n in TABLE_GRIDS))
                p_pred, p_direct = fitted_orders(TABLE_GRIDS, predicted, direct)
                mantissa, exponent = f'{abs(p_pred - p_direct):.1e}'.split('e')
                cells.extend((f'{p_pred:.4f}', f'{p_direct:.4f}',
                              fr'${mantissa}\times10^{{{int(exponent)}}}$'))
            rows.append(' & '.join(cells) + r' \\')
    rows.append(r'\bottomrule')
    (output_dir / STENCIL_TABLE).write_text('\n'.join(rows) + '\n', encoding='utf-8')
