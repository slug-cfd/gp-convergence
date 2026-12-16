"""Compare a GP stencil with a manufactured field defined in SymPy."""

from itertools import product
from math import factorial, fsum, prod
from typing import NamedTuple

import sympy as sym

from .gp_residual import stencil_weights
from .kernels import ell, h, point_value, x, y


class StencilResult(NamedTuple):
    weights: tuple
    exact: float
    approximation: float
    error: float
    predicted_error: float


def compare_stencil(field, offsets, *, at, n_intervals, length_scale, kernel='SE',
                    input_operator=point_value, output_operator=point_value,
                    target=None, degree=10, reference=None):
    """Evaluate the exact target, the stencil, and its signed Taylor prediction.

    Offsets and target are in grid units. at is the physical target location.
    Operators take a SymPy expression followed by its coordinate symbols.
    The Taylor derivatives come from reference, or from field if it is omitted.
    """
    coordinates = (x,) if len(at) == 1 else (x, y)
    if len(at) != len(coordinates) or degree < 0:
        raise ValueError('use a one- or two-dimensional target and a nonnegative Taylor degree')
    at = tuple(at)
    target = (0,)*len(at) if target is None else tuple(target)
    offsets = tuple(tuple(offset) for offset in offsets)
    if len(target) != len(at) or not offsets or any(len(offset) != len(at) for offset in offsets):
        raise ValueError('offsets, target, and at must have the same dimension')

    weights = stencil_weights(offsets, target, n_intervals, length_scale,
                              kernel=kernel, input_operator=input_operator,
                              output_operator=output_operator, at=at)
    spacing = 1/n_intervals
    args = (*coordinates, ell, h)
    sites = [tuple(a + spacing*(i-t) for a, i, t in zip(at, offset, target)) for offset in offsets]

    def evaluate(expression, sites):
        expression = sym.sympify(expression).doit()
        if expression.has(sym.Integral, sym.Derivative):
            raise ValueError('SymPy must be able to evaluate the operator on the field')
        values = sym.lambdify(args, expression, 'numpy')
        return [float(values(*site, float(length_scale), spacing)) for site in sites]

    field = sym.sympify(field)
    exact, = evaluate(output_operator(field, *coordinates), [at])
    observations = evaluate(input_operator(field, *coordinates), sites)
    approximation = fsum(w*value for w, value in zip(weights, observations))

    # Apply the same stencil and target operator to the reference Taylor polynomial.
    reference = field if reference is None else sym.sympify(reference)
    powers = [alpha for alpha in product(range(degree+1), repeat=len(at)) if sum(alpha) <= degree]
    derivatives = [sym.diff(reference, *zip(coordinates, alpha)) for alpha in powers]
    jet = sym.lambdify(args, derivatives, 'numpy')(*at, float(length_scale), spacing)
    taylor = sym.Add(*(
        float(value) * prod((coord-a)**power/factorial(power)
                            for coord, a, power in zip(coordinates, at, alpha) if power)
        for alpha, value in zip(powers, jet)
    ))
    modeled = evaluate(input_operator(taylor, *coordinates), sites)
    modeled_exact, = evaluate(output_operator(taylor, *coordinates), [at])
    predicted_error = fsum([w*value for w, value in zip(weights, modeled)] + [-modeled_exact])
    return StencilResult(weights, exact, approximation, approximation-exact, predicted_error)
