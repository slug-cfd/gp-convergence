"""Estimate finite-grid GP order using samples of the input field on one grid."""
from functools import lru_cache

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebvander
from numpy.polynomial.legendre import leggauss


def manufactured_field(x, y):
    return np.exp(-2*x)*np.sin(4*np.pi*y) + x*np.cos(2*np.pi*x)*np.exp(-y)


def fit_field(samples, x, degree, cell_width=0.0):
    """Fit a tensor Chebyshev polynomial on [0, 1]^2 to point or cell data."""
    if cell_width:
        nodes, weights = leggauss((degree+2)//2)
        shifted = 2*x[:, None]-1 + cell_width*nodes
        design = np.einsum('ijn,j->in', chebvander(shifted, degree), weights/2)
    else:
        design = chebvander(2*x-1, degree)
    first_axis = np.linalg.lstsq(design, samples, rcond=None)[0]
    return np.linalg.lstsq(design, first_axis.T, rcond=None)[0].T


@lru_cache(maxsize=None)
def reference_samples(average, n):
    """Supply only the values or cell averages available on the reference grid."""
    x = np.linspace(0, 1, n)
    if not average:
        return x, manufactured_field(x[:, None], x)
    width = 1/(n-1)
    x = (x[1:]+x[:-1])/2
    nodes, weights = leggauss(12)
    shifted = x[:, None] + .5*width*nodes
    values = manufactured_field(shifted[:, :, None, None], shifted[None, None, :, :])
    return x, np.einsum('iajb,a,b->ij', values, weights/2, weights/2)


@lru_cache(maxsize=None)
def derivative_basis(n, target, degree, terms):
    x = (np.arange(n-int(target != 0))+target)/(n-1)
    basis = chebvander(2*x-1, degree)
    identities = np.eye(degree+1)
    return tuple(basis[:, :degree+1-order] @ chebder(identities, m=order, scl=2)
                 for order in range(min(terms, degree+1)))


def modeled_error(moments, coefficients, x_basis, y_basis):
    """Take the mean absolute value after summing all signed Taylor terms."""
    x_derivatives = [basis @ coefficients for basis in x_basis]
    grouped = [np.zeros_like(x_derivatives[0]) for _ in y_basis]
    for (i, j), residual in moments.items():
        if i < len(x_basis) and j < len(y_basis) and residual:
            grouped[j] += float(residual) * x_derivatives[i]
    field = sum(part @ basis.T for part, basis in zip(grouped, y_basis))
    return float(np.mean(np.abs(field)))
