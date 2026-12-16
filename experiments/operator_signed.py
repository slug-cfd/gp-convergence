"""Full signed Taylor predictions for the paper's operator figures."""
from functools import lru_cache
import math

import matplotlib.pyplot as plt
import numpy as np

from src.ooa.gp_residual import stencil_weights, taylor_residual_moments
from stencil_helper_2D import get_points
from .convergence_plot_style import (
    COLORS, MARKERS, ORDER_LEGEND, PANEL_SIZE, plot_error_pair, style_grid_axes,
)
from .operator_leading import DERIVATIVES, direct_stencil_l1
from .peff_from_samples import derivative_basis, fit_field, modeled_error, reference_samples

REFERENCE_N = 32
FIT_DEGREE = 20
TAYLOR_TERMS = 11  # Degrees zero through ten.
STENCIL_STYLES = {'cross': 0, 'diamond': 1, 'blocky_diamond': 2, 'square': 3}


def slope(hs, values):
    if any(not math.isfinite(v) or v <= 0 for v in values):
        return float('nan')
    return float(np.polyfit(np.log(hs), np.log(values), 1)[0])


@lru_cache(maxsize=2)
def paper_field_fit(cell_average):
    x, samples = reference_samples(cell_average, REFERENCE_N)
    width = 1/(REFERENCE_N-1) if cell_average else 0.0
    return fit_field(samples, x, FIT_DEGREE, width)


def predicted_l1(n, target, moments, cell_average, terms=TAYLOR_TERMS):
    """Evaluate the signed residual on the reference-grid fit."""
    x_basis, y_basis = (derivative_basis(n, t, FIT_DEGREE, terms) for t in target)
    predicted = modeled_error(moments, paper_field_fit(cell_average), x_basis, y_basis)
    return predicted * len(x_basis[0]) * len(y_basis[0]) / (n-1)**2


@lru_cache(maxsize=512)
def operator_errors(n, offsets, target, derivative, cell_average, ell, terms=TAYLOR_TERMS,
                    *, measure=True, ell_over_h=None):
    """Return signed-residual and optional direct discrete L1 errors."""
    h = 1/(n-1)
    weights = stencil_weights(offsets, target, n-1, ell, derivative, cell_average,
                              ell_over_h=ell_over_h)
    moments = taylor_residual_moments(offsets, target, h, weights, derivative,
                                      cell_average=cell_average, terms=terms)
    direct = None
    if measure:
        axes = [(np.arange(n-int(t != 0))+t)*h for t in target]
        direct = direct_stencil_l1(h, offsets, target, derivative, cell_average, weights, *axes)
    return predicted_l1(n, target, moments, cell_average, terms), direct


def plot_operator_convergence(grids, series, conversion, cell_average, target, ell,
                              *, compare_stencils=False):
    grids = np.asarray(grids, dtype=int)
    spacings = 1/(grids-1)
    fig, ax = plt.subplots(figsize=PANEL_SIZE, layout='constrained')
    handles = []
    if compare_stencils:
        series = sorted(series, key=lambda item: STENCIL_STYLES[item[1]])
    for label, stencil, radius in series:
        offsets = tuple(map(tuple, get_points(1, stencil, radius)))
        args = (offsets, target, DERIVATIVES[conversion], cell_average, ell)
        predicted, direct = zip(*(operator_errors(int(n), *args) for n in grids))
        p_fit = slope(spacings[-3:], predicted[-3:])
        p_direct = slope(spacings[-3:], direct[-3:])
        index = STENCIL_STYLES[stencil] if compare_stencils else radius - 1
        handles.append(plot_error_pair(ax, grids, predicted, direct, COLORS[index],
                                       MARKERS[index], label, (p_fit, p_direct)))
        print(f'{label}: signed p={p_fit:.6f}, direct p={p_direct:.6f}, '
              f'finest signed/direct={predicted[-1] / direct[-1]:.6f}', flush=True)
    style_grid_axes(ax, grids, r'Discrete $L^1$ error', handles=handles, title=ORDER_LEGEND)
    return fig
