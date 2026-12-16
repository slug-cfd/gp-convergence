"""Time-marched heat and advection tests with signed spatial residuals."""

from math import ceil, fsum, prod
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import eval_hermitenorm

from experiments.convergence_plot_style import (
    COLORS, MARKERS, ORDER_LEGEND, PANEL_SIZE, plot_error_pair, style_grid_axes,
)
from src.ooa.gp_residual import stencil_weights, taylor_residual_moments
from stencil_helper_2D import get_points


GRIDS = (16, 32, 64, 128)
RADII = (1, 2, 3)
LENGTH_SCALE = 0.75
DIFFUSIVITY = 0.2
VELOCITY = (1.0, 0.5)
GAUSSIAN_CENTER = (0.30, 0.35)
GAUSSIAN_SIGMA = 0.13
HEAT_DEGREE = 10
ADVECTION_DEGREE = 11


def heat_derivative(axes, t, alpha):
    k = 2 * np.pi if len(axes) == 1 else 4 * np.pi
    amplitude = np.exp(-DIFFUSIVITY * len(axes) * k**2 * t)
    factors = [k**j * np.sin(k * x + (j % 4) * np.pi / 2) for x, j in zip(axes, alpha)]
    return amplitude * prod(factors)


def gaussian_derivative(axes, t, alpha):
    factors = []
    images = np.arange(-3, 4)
    for x, velocity, center, j in zip(axes, VELOCITY, GAUSSIAN_CENTER, alpha):
        displacement = (x - center - velocity * t + 0.5) % 1.0 - 0.5
        z = (displacement[..., None] + images) / GAUSSIAN_SIGMA
        terms = eval_hermitenorm(j, z) * np.exp(-0.5 * z**2)
        factors.append((-1 / GAUSSIAN_SIGMA)**j * np.sum(terms, axis=-1))
    return prod(factors)


def periodic_matrix(n, offsets, weights):
    dim = len(offsets[0])
    shape = (n,) * dim
    sites = np.indices(shape).reshape(dim, -1)
    shifts = np.asarray(offsets).T
    neighbors = (sites[:, None, :] + shifts[:, :, None]) % n
    columns = np.ravel_multi_index(neighbors, shape).ravel()
    rows = np.tile(np.arange(n**dim), len(offsets))
    values = np.repeat(weights, n**dim)
    return coo_matrix((values, (rows, columns)), shape=(n**dim, n**dim)).tocsr()


def rk4(generator, initial, final_time, steps):
    dt = final_time / steps
    u = initial.ravel().copy()
    for _ in range(steps):
        k1 = generator @ u
        k2 = generator @ (u + (dt / 2) * k1)
        k3 = generator @ (u + (dt / 2) * k2)
        k4 = generator @ (u + dt * k3)
        u += (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return u.reshape(initial.shape)


def run_case(n, offsets, exact_derivative, components, final_time, degree):
    dim = len(offsets[0])
    h = 1 / n
    target = (0,) * dim
    weights = np.zeros(len(offsets))
    residual = {}
    for derivative, coefficient in components:
        component_weights = stencil_weights(offsets, target, n, LENGTH_SCALE, derivative, False)
        weights += coefficient * np.asarray(component_weights)
        moments = taylor_residual_moments(offsets, target, h, component_weights, derivative, terms=degree + 1)
        for alpha, moment in moments.items():
            residual[alpha] = residual.get(alpha, 0) + coefficient * moment

    axes = np.ix_(*(np.arange(n) / n for _ in range(dim)))
    exact = exact_derivative(axes, final_time, target)
    initial = exact_derivative(axes, 0, target)
    norm = np.linalg.norm(exact.ravel())
    generator = periodic_matrix(n, offsets, np.asarray(weights, dtype=float))
    row_norm = fsum(map(abs, weights))
    steps = max(64, ceil(final_time / 0.0004), ceil(final_time * row_norm / 0.8))
    coarse_time = rk4(generator, initial, final_time, steps)
    numerical = rk4(generator, initial, final_time, 2 * steps)
    time_change = np.linalg.norm((numerical - coarse_time).ravel()) / norm
    direct = np.linalg.norm((numerical - exact).ravel()) / norm
    predicted_field = sum(float(moment) * exact_derivative(axes, final_time, alpha)
                          for alpha, moment in residual.items())
    predicted = final_time * np.linalg.norm(predicted_field.ravel()) / norm
    return predicted, direct, time_change, 2 * steps, fsum(weights)


def plot_benchmark(output_dir, dim, exact_derivative, components, final_time, degree, name):
    fig, ax = plt.subplots(figsize=PANEL_SIZE, layout='constrained')
    handles = []
    for radius, color, marker in zip(RADII, COLORS, MARKERS):
        if dim == 1:
            offsets = tuple((i,) for i in range(-radius, radius + 1))
        else:
            offsets = tuple(map(tuple, get_points(1, 'blocky_diamond', radius)))
        rows = [run_case(n, offsets, exact_derivative, components, final_time, degree)
                for n in GRIDS]
        predicted, direct, time_change, steps, constant = zip(*rows)
        orders = tuple(np.polyfit(-np.log(GRIDS), np.log(errors), 1)[0]
                       for errors in (predicted, direct))
        handles.append(plot_error_pair(ax, GRIDS, predicted, direct, color, marker,
                                       fr'$r_{{\rm gp}}={radius}$', orders))
        print(f'{name} r={radius}: predicted={orders[0]:.8f}, measured={orders[1]:.8f}',
              flush=True)
        for values in zip(GRIDS, predicted, direct, time_change, steps, constant):
            n, p, e, change, nt, mode = values
            print(f'  N={n}: prediction={p:.10e} error={e:.10e} '
                  f'dt-halving change / error={change/e:.3e} steps={nt} constant={mode:.3e}',
                  flush=True)
    style_grid_axes(ax, GRIDS, r'Relative $L^2$ error', handles=handles, title=ORDER_LEGEND)
    fig.savefig(output_dir / f'{name}_convergence_errors.pdf')
    plt.close(fig)


def run_pde_benchmarks(output_dir):
    out = Path(output_dir)
    diffusion = ((2,), DIFFUSIVITY)
    plot_benchmark(out, 1, heat_derivative, (diffusion,), 0.01, HEAT_DEGREE, '1d_diffusion')
    plot_benchmark(out, 2, heat_derivative,
                   (((2, 0), DIFFUSIVITY), ((0, 2), DIFFUSIVITY)), 0.001, HEAT_DEGREE, '2d_heat')
    plot_benchmark(out, 2, gaussian_derivative,
                   (((1, 0), -VELOCITY[0]), ((0, 1), -VELOCITY[1])), 0.25, ADVECTION_DEGREE, '2d_advection')
