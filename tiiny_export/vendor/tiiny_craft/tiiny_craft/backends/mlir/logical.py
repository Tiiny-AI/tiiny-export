"""MLIR implementations for logical operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ops.comparison import equal


def logical_not(x: ir.Value) -> ir.Value:
    """Zero is false; every nonzero value (including NaN) is true."""
    if not isinstance(x, ir.Value):
        raise TypeError("logical_not requires an IR tensor")
    return equal(x, 0)


def logical_and(lhs: ir.Value | int | float, rhs: ir.Value | int | float, *, broadcast: bool = True) -> ir.Value:
    from ...ops.logical import _logical_binary

    return _logical_binary(lhs, rhs, hmir.BinaryType.And, broadcast=broadcast)


def logical_or(lhs: ir.Value | int | float, rhs: ir.Value | int | float, *, broadcast: bool = True) -> ir.Value:
    from ...ops.logical import _logical_binary

    return _logical_binary(lhs, rhs, hmir.BinaryType.Or, broadcast=broadcast)


def logical_xor(lhs: ir.Value | int | float, rhs: ir.Value | int | float, *, broadcast: bool = True) -> ir.Value:
    from ...ops.logical import _logical_binary

    return _logical_binary(lhs, rhs, hmir.BinaryType.Xor, broadcast=broadcast)
