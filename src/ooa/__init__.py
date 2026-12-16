"""Gaussian-process stencils with SymPy kernels and operators."""

from .gp_residual import stencil_weights
from .kernels import ell, h, point_value, x, y
from .symbolic import compare_stencil

__all__ = ['compare_stencil', 'stencil_weights', 'point_value', 'ell', 'h', 'x', 'y']
