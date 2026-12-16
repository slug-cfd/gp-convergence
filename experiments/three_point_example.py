"""Generate the three-point SE derivative table for the periodic sine field."""

from math import cos, factorial, log2, pi, sin
from statistics import mean

import gmpy2 as gmp


def example_rows(ell=0.1, grids=(16, 32, 64, 128)):
    """Evaluate the closed-form stencil with a degree-seven signed residual."""
    frequency = 2 * pi
    previous = None
    for n in grids:
        h = 1 / n
        with gmp.ieee(128):
            epsilon_squared = (1/(n*gmp.mpfr(str(ell))))**2
            weight = epsilon_squared * gmp.exp(-epsilon_squared/2) / -gmp.expm1(-2*epsilon_squared)
            scaled_weight = float(weight)
            derivative_factor = 2*float(n*weight)
        phase = frequency * h
        degree_seven_sine = sum(
            (-1)**index * phase**degree / factorial(degree)
            for index, degree in enumerate(range(1, 8, 2))
        )
        mean_abs_cos = mean(abs(cos(frequency * j * h)) for j in range(n))
        predicted = abs(derivative_factor * degree_seven_sine - frequency) * mean_abs_cos
        direct = abs(derivative_factor * sin(phase) - frequency) * mean_abs_cos
        order = log2(previous / predicted) if previous is not None else None
        yield n, ell / h, 2 * scaled_weight - 1, scaled_weight / 3, predicted, direct, order
        previous = predicted


def write_example_table(output_dir):
    lines = []
    for n, ratio, r1, mu3, predicted, direct, order in example_rows():
        shown_order = f"{order:.3f}" if order is not None else "--"
        lines.append(f"{n} & {ratio:g} & {r1:#.4g} & {mu3:.4g} & "
                     f"{predicted:.6g} & {direct:.6g} & {shown_order} " + r"\\")
    lines.append(r"\bottomrule")
    (output_dir / "three_point_example_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    print("N,ell_over_h,r1,mu3,predicted_L1,direct_L1,predicted_order")
    for n, ratio, r1, mu3, predicted, direct, order in example_rows():
        shown_order = f"{order:.3f}" if order is not None else ""
        print(f"{n},{ratio:.4g},{r1:.4g},{mu3:.4g},{predicted:.6g},{direct:.6g},{shown_order}")
