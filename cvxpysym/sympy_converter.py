from __future__ import annotations

from typing import Any, Mapping

import cvxpy as cp
import numpy as np

from .converters import ConversionContext, prepare_symbol_map
from .errors import UnsupportedExpressionError

try:
    import sympy as sp
except Exception:  # pragma: no cover - optional dependency
    sp = None


def sympy_to_cvxpy(
    expr: Any,
    symbol_map: Mapping[Any, cp.Expression] | None = None,
    auto_create_missing: bool = True,
) -> cp.Expression | tuple[cp.Expression, dict[Any, cp.Expression]]:
    if sp is None:
        raise ImportError("sympy is required for sympy_to_cvxpy")

    prepared_symbol_map = prepare_symbol_map(symbol_map)
    context = ConversionContext(
        symbol_map=prepared_symbol_map,
        auto_create_symbols=auto_create_missing,
    )
    converted = _sympy_to_cvxpy(expr, context)
    if symbol_map is None:
        return converted, context.symbol_map
    return converted


def _sympy_to_cvxpy(expr: Any, context: ConversionContext) -> cp.Expression:
    if _is_sympy_matrix_element(expr):
        row_idx = int(expr.i)
        col_idx = int(expr.j)
        parent = expr.parent

        if _is_sympy_matrix_symbol(parent):
            parent_expr = context.resolve_symbol(parent)
            if len(parent_expr.shape) == 1:
                if col_idx != 0:
                    raise UnsupportedExpressionError(
                        "Invalid column index for vector-style matrix element."
                    )
                return parent_expr[row_idx]
            return parent_expr[row_idx, col_idx]

        if hasattr(parent, "as_explicit"):
            scalar_entry = parent.as_explicit()[row_idx, col_idx]
            return _sympy_to_cvxpy(scalar_entry, context)

        parent_expr = _sympy_to_cvxpy(parent, context)
        if len(parent_expr.shape) == 1:
            if col_idx != 0:
                raise UnsupportedExpressionError(
                    "Invalid column index for vector-style matrix element."
                )
            return parent_expr[row_idx]
        return parent_expr[row_idx, col_idx]

    if _is_sympy_matrix_symbol(expr):
        return context.resolve_symbol(expr)

    if _is_sympy_numeric_matrix(expr):
        return cp.Constant(np.array(expr.tolist(), dtype=float))

    if _is_sympy_matrix_add(expr):
        parts = [_sympy_to_cvxpy(arg, context) for arg in expr.args]
        out = parts[0]
        for part in parts[1:]:
            out = out + part
        return out

    if _is_sympy_matrix_mul(expr):
        scalar_factor = 1.0
        matrix_terms = []
        for arg in expr.args:
            if getattr(arg, "is_Number", False):
                scalar_factor *= float(arg)
            else:
                matrix_terms.append(_sympy_to_cvxpy(arg, context))

        if not matrix_terms:
            return cp.Constant(scalar_factor)

        out = matrix_terms[0]
        for term in matrix_terms[1:]:
            out = out @ term

        if scalar_factor != 1.0:
            return cp.Constant(scalar_factor) * out
        return out

    if _is_sympy_transpose(expr):
        return _sympy_to_cvxpy(expr.args[0], context).T

    if _is_sympy_symbolic_matrix(expr):
        return _sympy_matrix_to_cvxpy(expr, context)

    if expr.is_Number:
        return cp.Constant(float(expr))

    if expr.is_Symbol:
        return context.resolve_symbol(expr)

    if expr.func is sp.Add:
        parts = [_sympy_to_cvxpy(arg, context) for arg in expr.args]
        out = parts[0]
        for part in parts[1:]:
            out = out + part
        return out

    if expr.func is sp.Mul:
        constant_expr = cp.Constant(1.0)
        variable_terms = []

        for arg in expr.args:
            if arg.is_Number:
                constant_expr = constant_expr * float(arg)
                continue

            converted_arg = _sympy_to_cvxpy(arg, context)
            if converted_arg.is_constant():
                constant_expr = constant_expr * converted_arg
            else:
                variable_terms.append(converted_arg)

        if not variable_terms:
            return constant_expr

        if len(variable_terms) == 1:
            return constant_expr * variable_terms[0]

        raise UnsupportedExpressionError(
            "Only affine multiplication is supported (scalar/parameter * expression)."
        )

    if expr.func is sp.Pow:
        base_expr, exponent_expr = expr.args

        if exponent_expr.is_Number:
            exponent_value = float(exponent_expr)
            base_cvx = _sympy_to_cvxpy(base_expr, context)
            if exponent_value == 2.0:
                return cp.square(base_cvx)
            if exponent_value == 0.5:
                return cp.sqrt(base_cvx)

        raise UnsupportedExpressionError(
            "Only power atoms x**2 and x**0.5 are supported directly."
        )

    unary_map = {
        sp.exp: cp.exp,
        sp.log: cp.log,
        sp.sqrt: cp.sqrt,
        sp.Abs: cp.abs,
    }

    if expr.func in unary_map and len(expr.args) == 1:
        inner = _sympy_to_cvxpy(expr.args[0], context)
        return unary_map[expr.func](inner)

    raise UnsupportedExpressionError(
        f"Unsupported SymPy expression: {expr!r}. "
        "Only direct CVXPY atom mappings are allowed."
    )


def _is_sympy_matrix_symbol(expr: Any) -> bool:
    return sp is not None and hasattr(sp, "MatrixSymbol") and isinstance(expr, sp.MatrixSymbol)


def _is_sympy_numeric_matrix(expr: Any) -> bool:
    return _looks_like_sympy_matrix(expr) and all(
        getattr(entry, "is_number", False) for entry in expr
    )


def _is_sympy_symbolic_matrix(expr: Any) -> bool:
    return _looks_like_sympy_matrix(expr) and not _is_sympy_numeric_matrix(expr)


def _is_sympy_matrix_add(expr: Any) -> bool:
    return sp is not None and hasattr(sp, "MatAdd") and expr.func is sp.MatAdd


def _is_sympy_matrix_mul(expr: Any) -> bool:
    return sp is not None and hasattr(sp, "MatMul") and expr.func is sp.MatMul


def _is_sympy_transpose(expr: Any) -> bool:
    return sp is not None and hasattr(sp, "Transpose") and expr.func is sp.Transpose


def _is_sympy_matrix_element(expr: Any) -> bool:
    if sp is None:
        return False
    matrix_element_type = getattr(sp.matrices.expressions.matexpr, "MatrixElement", None)
    return matrix_element_type is not None and isinstance(expr, matrix_element_type)


def _sympy_matrix_to_cvxpy(expr: Any, context: ConversionContext) -> cp.Expression:
    rows, cols = expr.shape
    converted_entries: list[list[cp.Expression]] = []
    for row_idx in range(rows):
        row_entries: list[cp.Expression] = []
        for col_idx in range(cols):
            row_entries.append(_sympy_to_cvxpy(expr[row_idx, col_idx], context))
        converted_entries.append(row_entries)

    if cols == 1:
        return cp.hstack([converted_entries[row_idx][0] for row_idx in range(rows)])

    if rows == 1:
        return cp.hstack(converted_entries[0])

    return cp.bmat(converted_entries)


def _looks_like_sympy_matrix(expr: Any) -> bool:
    if sp is None:
        return False
    if isinstance(expr, sp.MatrixBase):
        return True
    return bool(getattr(expr, "is_Matrix", False)) and hasattr(expr, "shape")
