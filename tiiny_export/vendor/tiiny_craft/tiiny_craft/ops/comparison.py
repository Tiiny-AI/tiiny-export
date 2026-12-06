"""Elementwise comparisons producing INT8 masks usable by Where."""

from __future__ import annotations

from ..backends.mlir import comparison as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir._compare)
def _compare(lhs: Tensor | int | float, rhs: Tensor | int | float, kind: str, *, broadcast: bool) -> Tensor: ...


def equal(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    return _compare(lhs, rhs, "eq", broadcast=broadcast)


def not_equal(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    return _compare(lhs, rhs, "ne", broadcast=broadcast)


def less(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    return _compare(lhs, rhs, "lt", broadcast=broadcast)


def less_equal(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    return _compare(lhs, rhs, "le", broadcast=broadcast)


def greater(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    return _compare(lhs, rhs, "gt", broadcast=broadcast)


def greater_equal(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    return _compare(lhs, rhs, "ge", broadcast=broadcast)
