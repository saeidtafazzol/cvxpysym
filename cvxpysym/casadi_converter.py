from __future__ import annotations

from typing import Any, Mapping

import cvxpy as cp

from .converters import ConversionContext, prepare_symbol_map
from .errors import UnsupportedExpressionError

try:
    import casadi as ca
except Exception:  # pragma: no cover - optional dependency
    ca = None


def casadi_to_cvxpy(
    expr: Any,
    symbol_map: Mapping[Any, cp.Expression] | None = None,
    auto_create_missing: bool = True,
) -> cp.Expression | tuple[cp.Expression, dict[Any, cp.Expression]]:
    if ca is None:
        raise ImportError("casadi is required for casadi_to_cvxpy")

    if isinstance(expr, ca.MX):
        return _casadi_mx_to_cvxpy(expr, symbol_map, auto_create_missing)

    prepared_symbol_map = prepare_symbol_map(symbol_map)
    context = ConversionContext(
        symbol_map=prepared_symbol_map,
        auto_create_symbols=auto_create_missing,
    )
    converted = _casadi_to_cvxpy(expr, context)
    if symbol_map is None:
        return converted, context.symbol_map
    return converted


def _casadi_mx_to_cvxpy(
    expr: Any,
    symbol_map: Mapping[Any, cp.Expression] | None = None,
    auto_create_missing: bool = True,
) -> cp.Expression | tuple[cp.Expression, dict[Any, cp.Expression]]:
    prepared_symbol_map = prepare_symbol_map(symbol_map)
    context = ConversionContext(
        symbol_map=prepared_symbol_map,
        auto_create_symbols=auto_create_missing,
    )
    converted = _casadi_to_cvxpy(expr, context)

    if symbol_map is None:
        return converted, context.symbol_map
    return converted


def _casadi_to_cvxpy(expr: Any, context: ConversionContext) -> cp.Expression:
    if expr.is_constant():
        return _casadi_constant(expr)

    if _is_casadi_symbol(expr):
        return context.resolve_symbol(expr)

    if _casadi_op(expr, "OP_ADD"):
        return _casadi_to_cvxpy(expr.dep(0), context) + _casadi_to_cvxpy(expr.dep(1), context)

    if _casadi_op(expr, "OP_SUB"):
        return _casadi_to_cvxpy(expr.dep(0), context) - _casadi_to_cvxpy(expr.dep(1), context)

    if _casadi_op(expr, "OP_NEG"):
        return -_casadi_to_cvxpy(expr.dep(0), context)

    if _casadi_op(expr, "OP_TWICE"):
        return cp.Constant(2.0) * _casadi_to_cvxpy(expr.dep(0), context)

    if _casadi_op(expr, "OP_MTIMES"):
        if expr.n_dep() == 3:
            acc_expr = _casadi_to_cvxpy(expr.dep(0), context)
            left_expr = _casadi_to_cvxpy(expr.dep(1), context)
            right_expr = _casadi_to_cvxpy(expr.dep(2), context)
            if _is_cvxpy_scalar(left_expr) or _is_cvxpy_scalar(right_expr):
                prod = left_expr * right_expr
            else:
                prod = left_expr @ right_expr
            return prod + acc_expr

        left_expr = _casadi_to_cvxpy(expr.dep(0), context)
        right_expr = _casadi_to_cvxpy(expr.dep(1), context)
        if _is_cvxpy_scalar(left_expr) or _is_cvxpy_scalar(right_expr):
            return left_expr * right_expr
        try:
            return left_expr @ right_expr
        except Exception:
            if not _casadi_is_scalar(expr):
                return _casadi_matrix_expr_to_cvxpy(expr, context)
            raise

    if _casadi_op(expr, "OP_MUL"):
        left = expr.dep(0)
        right = expr.dep(1)
        if left.is_constant() and _casadi_is_scalar(left):
            return cp.Constant(_casadi_scalar(left)) * _casadi_to_cvxpy(right, context)
        if right.is_constant() and _casadi_is_scalar(right):
            return cp.Constant(_casadi_scalar(right)) * _casadi_to_cvxpy(left, context)

        left_expr = _casadi_to_cvxpy(left, context)
        right_expr = _casadi_to_cvxpy(right, context)
        if _is_cvxpy_scalar(left_expr) or _is_cvxpy_scalar(right_expr):
            return left_expr * right_expr
        try:
            return left_expr @ right_expr
        except Exception:
            if not _casadi_is_scalar(expr):
                return _casadi_matrix_expr_to_cvxpy(expr, context)
            raise

    if _casadi_op(expr, "OP_DIV"):
        numerator = expr.dep(0)
        denominator = expr.dep(1)
        if denominator.is_constant():
            den = _casadi_scalar(denominator)
            return _casadi_to_cvxpy(numerator, context) / den
        raise UnsupportedExpressionError(
            "Only division by scalar constants is supported."
        )

    if _casadi_op(expr, "OP_SQ"):
        return cp.square(_casadi_to_cvxpy(expr.dep(0), context))

    if _casadi_op(expr, "OP_POW"):
        base = expr.dep(0)
        exponent = expr.dep(1)
        if exponent.is_constant():
            p = _casadi_scalar(exponent)
            if p == 2.0:
                return cp.square(_casadi_to_cvxpy(base, context))
            if p == 0.5:
                return cp.sqrt(_casadi_to_cvxpy(base, context))
        raise UnsupportedExpressionError(
            "Only power atoms x**2 and x**0.5 are supported directly."
        )

    if _casadi_op(expr, "OP_EXP"):
        return cp.exp(_casadi_to_cvxpy(expr.dep(0), context))

    if _casadi_op(expr, "OP_LOG"):
        return cp.log(_casadi_to_cvxpy(expr.dep(0), context))

    if _casadi_op(expr, "OP_SQRT"):
        return cp.sqrt(_casadi_to_cvxpy(expr.dep(0), context))

    if _casadi_op(expr, "OP_FABS"):
        return cp.abs(_casadi_to_cvxpy(expr.dep(0), context))

    if _casadi_op(expr, "OP_TRANSPOSE"):
        return _casadi_to_cvxpy(expr.dep(0), context).T

    if _casadi_op(expr, "OP_GETNONZEROS"):
        parent = _casadi_to_cvxpy(expr.dep(0), context)
        flat = cp.reshape(parent, (int(parent.size),), order="F")
        if int(expr.numel()) == 1:
            return flat[0]
        return cp.reshape(flat, (int(expr.size1()), int(expr.size2())), order="F")

    if not _casadi_is_scalar(expr):
        return _casadi_matrix_expr_to_cvxpy(expr, context)

    raise UnsupportedExpressionError(
        f"Unsupported CasADi expression: {expr}. "
        "Only direct CVXPY atom mappings are allowed."
    )


def _is_casadi_symbol(expr: Any) -> bool:
    return expr.is_symbolic() and expr.n_dep() == 0


def _casadi_scalar(expr: Any) -> float:
    try:
        return float(expr)
    except Exception:
        dm = ca.DM(expr)
        if dm.numel() != 1:
            raise UnsupportedExpressionError("Only scalar CasADi constants are supported.")
        return float(dm)


def _casadi_constant(expr: Any) -> cp.Constant:
    dm = _casadi_to_dm(expr)
    if dm.numel() == 1:
        return cp.Constant(float(dm))
    return cp.Constant(dm.full())


def _casadi_is_scalar(expr: Any) -> bool:
    return int(expr.size1()) == 1 and int(expr.size2()) == 1


def _is_cvxpy_scalar(expr: cp.Expression) -> bool:
    return expr.shape == ()


def _casadi_op(expr: Any, op_name: str) -> bool:
    op = getattr(ca, op_name, None)
    if op is None:
        return False
    try:
        return expr.is_op(op)
    except Exception:
        return False


def _casadi_matrix_expr_to_cvxpy(expr: Any, context: ConversionContext) -> cp.Expression:
    rows = int(expr.size1())
    cols = int(expr.size2())
    entries = []
    for row_idx in range(rows):
        row_entries = []
        for col_idx in range(cols):
            row_entries.append(_casadi_to_cvxpy(expr[row_idx, col_idx], context))
        entries.append(row_entries)
    return cp.bmat(entries)


def _casadi_to_dm(expr: Any) -> Any:
    try:
        return ca.DM(expr)
    except Exception:
        try:
            return ca.DM(ca.evalf(expr))
        except Exception as error:
            raise UnsupportedExpressionError(
                f"Unable to convert CasADi constant to numeric value: {expr}"
            ) from error




