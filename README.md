# cvxpysym

Lightweight converters from SymPy/CasADi expressions to CVXPY atoms (strict mapping only).

## What it does
- Converts supported SymPy and CasADi (`SX`, `MX`) expressions into CVXPY expressions.
- Supports optional symbol mapping (`Variable` / `Parameter`) with auto-creation for missing symbols.

## Quick usage
```python
import sympy as sp
from cvxpysym import sympy_to_cvxpy

x = sp.Symbol("x")
expr = sp.exp(x**2)
cvx_expr, symbol_map = sympy_to_cvxpy(expr)
```

## Examples
- `sympy_example_usage.py`
- `casadi_example_usage.py`
- `inverse_pendulum_scp.ipynb`
