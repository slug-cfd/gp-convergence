"""Evaluate the stencil error for the 2D manufactured solution."""

from cmath import exp, sinh, cosh
from math import fsum, pi

import numpy as np


DERIVATIVES = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))


def complex_sum(values):
    return complex(fsum(z.real for z in values), fsum(z.imag for z in values))


def direct_stencil_l1(h, offsets, target, derivative, cell_average, weights, x, y):
    """Apply the full stencil to the analytic benchmark in double precision."""
    shifts = [(h * (i-target[0]), h * (j-target[1])) for i, j in offsets]
    qx, qy = derivative

    def cell_factor(a):
        z = a*h/2
        if not cell_average or z == 0:
            return 1.0, 0.0
        return sinh(z)/z, (h/2)*(z*cosh(z)-sinh(z))/z**2

    def response(a, b):
        x_factor, x_factor_derivative = cell_factor(a)
        y_factor, _ = cell_factor(b)
        terms = [w * exp(a*dx+b*dy) for w, (dx, dy) in zip(weights, shifts)]
        raw = complex_sum(terms)
        raw_derivative = complex_sum([dx*value for (dx, _), value in zip(shifts, terms)])
        value = y_factor*x_factor*raw - a**qx*b**qy
        grad = y_factor*(x_factor_derivative*raw+x_factor*raw_derivative)
        if qx:
            grad -= qx*a**(qx-1)*b**qy
        return value, grad

    multiplier, differentiated = response(2j*pi, -1)
    sine, _ = response(-2, 4j*pi)
    first = np.outer(np.exp(-2*x), np.imag(sine*np.exp(4j*pi*y)))
    second = np.outer(np.real(np.exp(2j*pi*x)*(x*multiplier+differentiated)), np.exp(-y))
    return h**2 * np.sum(np.abs(first+second))
