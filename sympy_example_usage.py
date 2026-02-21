from pathlib import Path
import sys

import cvxpy as cp
import sympy as sp

sys.path.append(str(Path(__file__).parent / "src"))

from cvxpysym import sympy_to_cvxpy


x = sp.Symbol("x")

sympy_expr = sp.exp(x**2)
cvx_expr, auto_symbols = sympy_to_cvxpy(sympy_expr)

print("SymPy:", sympy_expr)
print("CVXPY:", cvx_expr)
print("Auto symbols:", auto_symbols)
print("Top-level is exp atom:", isinstance(cvx_expr, cp.atoms.elementwise.exp.exp))
print("Inner is an atom:", isinstance(cvx_expr.args[0], cp.atoms.atom.Atom))
print("Inner atom name:", cvx_expr.args[0].name())

A = sp.MatrixSymbol("A", 2, 2)
b = sp.MatrixSymbol("b", 2, 1)
matrix_expr = A * b + 2 * b
matrix_cvx_expr, matrix_symbols = sympy_to_cvxpy(matrix_expr)

print("Matrix SymPy:", matrix_expr)
print("Matrix CVXPY:", matrix_cvx_expr)
print("Matrix CVXPY shape:", matrix_cvx_expr.shape)
print("Auto matrix symbols:", matrix_symbols)

y = sp.symbols("y")

div = x+y
div_cvx, div_symbols = sympy_to_cvxpy(div)

print(div_cvx)
