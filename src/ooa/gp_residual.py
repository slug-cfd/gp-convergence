"""Squared-exponential GP weights and signed Taylor residuals."""

from functools import lru_cache
from itertools import product
from math import factorial, fsum, prod

import gmpy2 as gmp

from .kernels import (
    cell_to_cell, cell_to_point, kernel_function, point_kernels, point_value, se,
    symbolic_covariances, x, y,
)
from .quad_weights import double_weights, solve


def covariance_system(offsets, target, ell_over_h, derivative, cell_average=False, kernel='SE'):
    """Assemble covariance and differentiated cross-covariance in grid units."""
    points = [tuple(gmp.mpfr(str(xi)) for xi in point) for point in offsets]
    star = tuple(gmp.mpfr(str(xi)) for xi in target)
    lam = gmp.mpfr(ell_over_h)

    if cell_average:
        if kernel != 'SE':
            raise ValueError('cell-average covariances are implemented for SE')
        cov = kernel_function(cell_to_cell, (x,), (0,))
        cross = [kernel_function(cell_to_point, (x,), (order,)) for order in derivative]

        def covariance(delta):
            return prod(cov(dx, lam) for dx in delta)

        def target_covariance(delta):
            return prod(func(dx, lam) for func, dx in zip(cross, delta))
    else:
        coordinates = (x,) if len(star) == 1 else (x, y)
        if kernel == 'SE' and len(star) == 1:
            expression = se
        else:
            expression = point_kernels[kernel] if isinstance(kernel, str) else kernel
        cov = kernel_function(expression, coordinates, (0,)*len(star))
        cross = kernel_function(expression, coordinates, derivative)

        def covariance(delta):
            return cov(*delta, lam)

        def target_covariance(delta):
            return cross(*delta, lam)

    covariance = lru_cache(maxsize=None)(covariance)

    def cov_at(a, b):
        return covariance(tuple(first-second for first, second in zip(a, b)))

    def cross_at(a, b):
        return target_covariance(tuple(first-second for first, second in zip(a, b)))

    return assemble_covariance(points, star, cov_at, cross_at)


def assemble_covariance(points, target, covariance, cross_covariance):
    n = len(points)
    matrix = [[None]*n for _ in points]
    rhs = []
    for i, point in enumerate(points):
        for j, other in enumerate(points[:i+1]):
            matrix[i][j] = matrix[j][i] = covariance(point, other)
        rhs.append(cross_covariance(target, point))
    return matrix, rhs


@lru_cache(maxsize=512)
def stencil_weights(offsets, target, n_intervals, ell, derivative=None, cell_average=False,
                    *, kernel='SE', ell_over_h=None, input_operator=None,
                    output_operator=None, at=None):
    """Build and scale the stencil in binary128, then return its binary64 weights."""
    with gmp.ieee(128):
        ratio = (gmp.mpfr(str(ell))*n_intervals if ell_over_h is None
                 else gmp.mpfr(str(ell_over_h)))
        if input_operator is not None or output_operator is not None:
            if derivative is not None or cell_average:
                raise ValueError('specify the derivative and averaging in the symbolic operators')
            coordinates = (x,) if len(target) == 1 else (x, y)
            if isinstance(kernel, str):
                kernel = se if kernel == 'SE' and len(target) == 1 else point_kernels[kernel]
            cov, cross = symbolic_covariances(kernel, coordinates, input_operator or point_value,
                                              output_operator or point_value)
            spacing = 1/gmp.mpfr(n_intervals)
            length = ratio*spacing
            star = tuple(gmp.mpfr(str(t)) for t in (at if at is not None else (0,)*len(target)))
            shift = tuple(gmp.mpfr(str(t)) for t in target)
            points = [tuple(a + (gmp.mpfr(str(i))-t)*spacing for a, i, t in zip(star, offset, shift))
                      for offset in offsets]
            matrix, rhs = assemble_covariance(
                points, star, lambda a, b: gmp.mpfr(cov(*a, *b, length, spacing)),
                lambda a, b: gmp.mpfr(cross(*a, *b, length, spacing)),
            )
            # The symbolic operators act in physical coordinates.
            return double_weights(solve(matrix, rhs), n_intervals, ())

        derivative = (0,)*len(target) if derivative is None else derivative
        matrix, rhs = covariance_system(offsets, target, ratio, derivative, cell_average, kernel)
        return double_weights(solve(matrix, rhs), n_intervals, derivative)


def taylor_residual_moments(offsets, target, h, weights, derivative, *,
                            cell_average=False, terms=20):
    """Return signed Taylor coefficients of the rounded, physical stencil."""
    factorials = [factorial(n) for n in range(terms)]
    tables = []
    for point in offsets:
        axes = []
        for offset, center in zip(point, target):
            x = float(offset) - float(center)
            if cell_average:
                vals = [((x+.5)**(n+1) - (x-.5)**(n+1))/(n+1) for n in range(terms)]
            else:
                vals = [x**n for n in range(terms)]
            axes.append([value/f for value, f in zip(vals, factorials)])
        tables.append(axes)
    moments = {}
    for alpha in product(range(terms), repeat=len(target)):
        degree = sum(alpha)
        if degree < terms:
            values = [weight * prod(table[a][n] for a, n in enumerate(alpha))
                      for weight, table in zip(weights, tables)]
            # Keep the target subtraction in the same compensated sum.
            values.append(-1.0/h**degree if alpha == derivative else 0.0)
            moments[alpha] = h**degree * fsum(values)
    return moments
