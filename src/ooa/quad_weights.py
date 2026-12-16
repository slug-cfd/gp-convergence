"""IEEE binary128 arithmetic for the stencil solves."""

import gmpy2 as gmp


def solve(matrix, rhs):
    """Solve a small dense system with partial pivoting in the active context."""
    n = len(rhs)
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(matrix[i][k]))
        if matrix[pivot][k] == 0:
            raise ArithmeticError('singular binary128 covariance')
        matrix[k], matrix[pivot] = matrix[pivot], matrix[k]
        rhs[k], rhs[pivot] = rhs[pivot], rhs[k]
        for i in range(k+1, n):
            factor = matrix[i][k] / matrix[k][k]
            for j in range(k+1, n):
                matrix[i][j] = gmp.fma(-factor, matrix[k][j], matrix[i][j])
            rhs[i] = gmp.fma(-factor, rhs[k], rhs[i])

    weights = [gmp.mpfr(0)] * n
    for i in range(n-1, -1, -1):
        tail = sum(matrix[i][j] * weights[j] for j in range(i+1, n))
        weights[i] = (rhs[i] - tail) / matrix[i][i]
    return weights


def double_weights(weights, n_intervals, derivative):
    scale = gmp.mpfr(n_intervals)**sum(derivative)
    rounded = tuple(float(weight * scale) for weight in weights)
    if not all(map(gmp.is_finite, rounded)):
        raise ArithmeticError('nonfinite stencil weights after rounding to binary64')
    return rounded


def inverse(matrix):
    """Invert a covariance matrix in the active precision for the conditioning plot."""
    n = len(matrix)
    rows = [row + [gmp.mpfr(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[pivot] = rows[pivot], rows[k]
        diagonal = rows[k][k]
        rows[k] = [value/diagonal for value in rows[k]]
        for i in range(n):
            if i != k:
                factor = rows[i][k]
                rows[i] = [gmp.fma(-factor, a, b) for a, b in zip(rows[k], rows[i])]
    return [row[n:] for row in rows]
