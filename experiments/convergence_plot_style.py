"""Shared styling for the paper's grid-convergence plots."""

from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator


PANEL_SIZE = (6.5, 4.5)
COLORS = ('#CC396B', '#2579BC', '#39803C', '#6334A7', '#C97619')
MARKERS = ('o', 's', 'D', '^')
LINE_WIDTH = 2.6
MARKER_SIZE = 5.5
MARKER_EDGE_WIDTH = 1.2
ORDER_LEGEND = 'Order (prediction / numerical)'


def plot_error_pair(ax, grids, predicted, numerical, color, marker, label, orders):
    """Plot the prediction and numerical samples and return their legend key."""
    edge = tuple(.62 * channel for channel in to_rgb(color))
    ax.loglog(grids, predicted, '-', color=color, lw=LINE_WIDTH)
    ax.loglog(grids, numerical, linestyle='none', marker=marker, mfc='white',
              color=edge, mew=MARKER_EDGE_WIDTH, ms=MARKER_SIZE, zorder=3)
    predicted_order, numerical_order = orders
    return Line2D([], [], color=color, lw=LINE_WIDTH, marker=marker, mfc='white',
                  mec=edge, mew=MARKER_EDGE_WIDTH, ms=MARKER_SIZE,
                  label=f'{label} ({predicted_order:.2f} / {numerical_order:.2f})')


def style_grid_axes(ax, grids, ylabel, *, legend_loc='lower left', **legend_options):
    ax.set_xlabel(r'Grid size $N$', fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.tick_params(labelsize=12)
    ax.set_xticks(grids, [str(n) for n in grids])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(True, which='major', color='0.85', linewidth=.6)
    ax.legend(loc=legend_loc, fontsize=11, title_fontsize=11, **legend_options)
