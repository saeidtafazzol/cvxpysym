from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass
from typing import Any, Mapping

import cvxpy as cp

from .errors import UnsupportedExpressionError

try:
    import casadi as ca
except Exception:  # pragma: no cover - optional dependency
    ca = None

try:
    import sympy as sp
except Exception:  # pragma: no cover - optional dependency
    sp = None


@dataclass(frozen=True)
class ConversionContext:
    symbol_map: dict[Any, cp.Expression]
    allow_name_lookup: bool = True
    auto_create_symbols: bool = False

    def resolve_symbol(self, symbol: Any) -> cp.Expression:
        try:
            if symbol in self.symbol_map:
                return self.symbol_map[symbol]
        except Exception:
            pass

        if self.allow_name_lookup:
            name = get_symbol_name(symbol)
            if name is not None and name in self.symbol_map:
                return self.symbol_map[name]

        if self.auto_create_symbols:
            variable = create_cvxpy_variable_for_symbol(symbol, len(self.symbol_map))
            try:
                self.symbol_map[symbol] = variable
            except Exception:
                pass
            name = get_symbol_name(symbol)
            if name is not None and name not in self.symbol_map:
                self.symbol_map[name] = variable
            return variable

        raise UnsupportedExpressionError(
            f"No CVXPY symbol mapping found for {symbol!r}. "
            "Add it to symbol_map (by object or by name)."
        )


def get_symbol_name(symbol: Any) -> str | None:
    if hasattr(symbol, "name"):
        try:
            value = symbol.name
            if callable(value):
                value = value()
            if isinstance(value, str):
                return value
        except Exception:
            pass

    text = str(symbol)
    return text if text else None


def create_cvxpy_variable_for_symbol(symbol: Any, index: int) -> cp.Variable:
    name = get_symbol_name(symbol) or f"var_{index}"
    shape = get_symbol_shape(symbol)
    if shape is None:
        return cp.Variable(name=name)
    return cp.Variable(shape=shape, name=name)


def get_symbol_shape(symbol: Any) -> tuple[int, int] | None:
    if sp is not None and hasattr(sp, "MatrixSymbol") and isinstance(symbol, sp.MatrixSymbol):
        return int(symbol.shape[0]), int(symbol.shape[1])

    if ca is None or not isinstance(symbol, (ca.SX, ca.MX)):
        return None

    rows = int(symbol.size1())
    cols = int(symbol.size2())
    if rows == 1 and cols == 1:
        return None
    return rows, cols


def to_cvxpy(
    expr: Any,
    symbol_map: Mapping[Any, cp.Expression] | None = None,
    auto_create_missing: bool = True,
) -> cp.Expression | tuple[cp.Expression, dict[Any, cp.Expression]]:
    from .casadi_converter import casadi_to_cvxpy
    from .sympy_converter import sympy_to_cvxpy

    if sp is not None and isinstance(expr, sp.Basic):
        return sympy_to_cvxpy(
            expr,
            symbol_map=symbol_map,
            auto_create_missing=auto_create_missing,
        )

    if ca is not None and isinstance(expr, (ca.SX, ca.MX)):
        return casadi_to_cvxpy(
            expr,
            symbol_map=symbol_map,
            auto_create_missing=auto_create_missing,
        )

    raise UnsupportedExpressionError(
        "Unsupported expression type. Expected SymPy or CasADi expression."
    )


def prepare_symbol_map(
    symbol_map: Mapping[Any, cp.Expression] | None,
) -> dict[Any, cp.Expression]:
    if symbol_map is None:
        return {}
    if isinstance(symbol_map, MutableMapping):
        return symbol_map
    return dict(symbol_map)
