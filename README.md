# Convergence Analysis of Kernel-Based Numerical Methods

Code for *Convergence Analysis of Kernel-Based Numerical Methods* by Chris DeGrendele and Dongwook Lee.

Predict the error and convergence rate of a Gaussian-process stencil from its signed Taylor residual. Use those predictions to compare stencil geometries or screen kernel length scales before running a full simulation.

Define the **kernel, input operator, and target operator in SymPy**. The same interface handles point values, cell averages, and derivatives. SymPy handles the calculus, and the stencil weights get **quadruple precision** before they go to work in double.

## Reproduce the paper

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_paper_plots.py
```

This regenerates the paper’s figures and tables in [results/](results/).

## Define your own stencil

Here we give the stencil samples of a sine wave’s first derivative and ask for its second derivative. The two `diff` calls define what goes in and what comes out.

```python
import sympy as sp
from src.ooa import compare_stencil, ell, x

result = compare_stencil(
    sp.sin(x), [(-1,), (0,), (1,)],
    kernel=sp.exp(-x**2 / (2 * ell**2)),
    input_operator=lambda f, x: sp.diff(f, x),
    output_operator=lambda f, x: sp.diff(f, x, 2),
    at=(0.2,), n_intervals=32, length_scale=0.1,
)
print(result.exact, result.approximation, result.error, result.predicted_error)
```

Each operator takes the SymPy expression and its coordinate symbols. The
kernel and field transforms need to evaluate in SymPy. Use
`point_value` for point samples, `h` for the grid spacing in integral bounds, and
`x, y` for 2D stencils. A callable kernel can also take two coordinate tuples
if it depends on their absolute positions.
