from pathlib import Path
import sys

import cvxpy as cp
import casadi as ca

sys.path.append(str(Path(__file__).parent / "src"))

from cvxpysym import casadi_to_cvxpy


x = ca.SX.sym("x")

casadi_expr = ca.exp(x**2)
cvx_expr, auto_symbols = casadi_to_cvxpy(casadi_expr)

print("CasADi:", casadi_expr)
print("CVXPY:", cvx_expr)
print("Auto symbols:", auto_symbols)
print("Top-level is exp atom:", isinstance(cvx_expr, cp.atoms.elementwise.exp.exp))
print("Inner is an atom:", isinstance(cvx_expr.args[0], cp.atoms.atom.Atom))
print("Inner atom name:", cvx_expr.args[0].name())

A = ca.SX.sym("A", 2, 2)
b = ca.SX.sym("b", 2, 1)
matrix_expr = ca.mtimes(A, b) + 2 * b
matrix_cvx_expr, matrix_symbols = casadi_to_cvxpy(matrix_expr)

print("Matrix CasADi:", matrix_expr)
print("Matrix CVXPY:", matrix_cvx_expr)
print("Matrix CVXPY shape:", matrix_cvx_expr.shape)
print("Auto matrix symbols:", matrix_symbols)

mx_x = ca.MX.sym("mx_x")
mx_expr = ca.exp(mx_x**2)
mx_cvx_expr, mx_symbols = casadi_to_cvxpy(mx_expr)

print("MX CasADi:", mx_expr)
print("MX CVXPY:", mx_cvx_expr)
print("MX auto symbols:", mx_symbols)

mx_A = ca.MX.sym("A", 2, 2)
mx_b = ca.MX.sym("b", 2, 1)
mx_matrix_expr = ca.mtimes(mx_A, mx_b) + 2 * mx_b
mx_matrix_cvx_expr, mx_matrix_symbols = casadi_to_cvxpy(mx_matrix_expr)

print("MX Matrix CasADi:", mx_matrix_expr)
print("MX Matrix CVXPY:", mx_matrix_cvx_expr)
print("MX Matrix CVXPY shape:", mx_matrix_cvx_expr.shape)
print("MX Auto matrix symbols:", mx_matrix_symbols)
