"""Symbolic kernels and their target derivatives."""

from functools import lru_cache

import gmpy2 as gmp
import sympy as sym
from sympy.printing.pycode import PythonCodePrinter


ell, h = sym.symbols('ell h', positive=True)
x, y = sym.symbols('x y', real=True)
r = sym.sqrt(x*x + y*y)
se = sym.exp(-x*x/(2*ell**2))

# The half-integer Matérn kernels are polynomials in z times exp(-z).
z = sym.Symbol('z')
matern_polynomials = {
    5: 1 + z + z**2/3,
    9: 1 + z + 3*z**2/7 + 2*z**3/21 + z**4/105,
    11: 1 + z + 4*z**2/9 + z**3/9 + z**4/63 + z**5/945,
}
point_kernels = {'SE': se * se.subs(x, y)}
for twice_nu, polynomial in matern_polynomials.items():
    point_kernels[f'Matérn {twice_nu}/2'] = (
        polynomial * sym.exp(-z)
    ).subs(z, sym.sqrt(twice_nu)*r/ell)

# SE cell averages factor by axis. These are the first and second primitives.
first_integral = sym.sqrt(sym.pi/2)*ell*sym.erf(x/(sym.sqrt(2)*ell))
second_integral = x*first_integral + ell**2*se
cell_to_point = first_integral.subs(x, x+sym.Rational(1, 2)) - first_integral.subs(x, x-sym.Rational(1, 2))
cell_to_cell = second_integral.subs(x, x+1) - 2*second_integral + second_integral.subs(x, x-1)


class QuadPrinter(PythonCodePrinter):
    def _print_Rational(self, value):
        return f'(mpfr({value.p})/{value.q})'

    def _print_Float(self, value):
        return f'mpfr({str(value)!r})'

    def _print_Pi(self, value):
        return 'const_pi()'


@lru_cache(maxsize=None)
def kernel_function(expression, coordinates, derivative):
    if any(derivative):
        expression = sym.simplify(sym.diff(expression, *zip(coordinates, derivative)))
        origin = dict.fromkeys(coordinates, 0)
        if expression.subs(origin, simultaneous=True).has(sym.nan, sym.zoo):
            # For the smooth radial kernels, take the limit along the x-axis.
            axis = expression.subs(dict.fromkeys(coordinates[1:], 0))
            value = sym.limit(axis, coordinates[0], 0, dir='+')
            at_origin = sym.And(*(sym.Eq(coord, 0) for coord in coordinates))
            expression = sym.Piecewise((value, at_origin), (expression, True))
    return quad_function(expression, (*coordinates, ell))


def quad_function(expression, arguments):
    if expression.has(sym.Integral, sym.Derivative):
        raise ValueError('SymPy must be able to evaluate the operator on the chosen kernel')
    if expression.free_symbols.difference(arguments):
        raise ValueError('substitute the kernel parameters other than ell and h')
    names = ('mpfr', 'exp', 'sqrt', 'erf', 'erfc', 'const_pi', 'log',
             'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'sinh', 'cosh', 'tanh')
    functions = {name: getattr(gmp, name) for name in names}
    return sym.lambdify(arguments, expression, modules=[functions],
                        printer=QuadPrinter({'fully_qualified_modules': False}))


def point_value(field, *coordinates):
    return field


@lru_cache(maxsize=None)
def symbolic_covariances(kernel, coordinates, input_operator, output_operator):
    left = tuple(sym.Dummy(str(coord) + '_left', real=True) for coord in coordinates)
    right = tuple(sym.Dummy(str(coord) + '_right', real=True) for coord in coordinates)
    arguments = (*left, *right, ell, h)
    if callable(kernel):
        covariance = sym.sympify(kernel(left, right))
    else:
        covariance = sym.sympify(kernel).xreplace({coord: a-b for coord, a, b in zip(coordinates, left, right)})
    observed = sym.sympify(input_operator(covariance, *right)).doit()

    def transformed(operator):
        expression = sym.simplify(sym.sympify(operator(observed, *left)).doit())
        same_point = expression.xreplace(dict(zip(right, left)))
        if same_point.has(sym.nan, sym.zoo):
            # Smooth radial kernels can have a removable singularity on the diagonal.
            delta = sym.Dummy('delta', real=True)
            along_axis = expression.xreplace(dict(zip(right, (-delta+left[0], *left[1:]))))
            value = sym.limit(along_axis, delta, 0, dir='+')
            if value.has(sym.nan, sym.zoo, sym.oo, -sym.oo):
                raise ValueError('the chosen kernel and operator have no finite coincidence limit')
            coincident = sym.And(*(sym.Eq(a, b) for a, b in zip(left, right)))
            expression = sym.Piecewise((value, coincident), (expression, True))
        return quad_function(expression, arguments)

    return transformed(input_operator), transformed(output_operator)
