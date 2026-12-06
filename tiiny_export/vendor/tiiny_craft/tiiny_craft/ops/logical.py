"""Native logical Binary operations with explicit numeric-to-mask adaptation."""

from __future__ import annotations

from typing import Any

from ..backends.mlir import logical as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .binary import _binary, _prepare_operands
from .comparison import not_equal


@operation(_mlir.logical_not)
def logical_not(x: Tensor) -> Tensor:
    """Zero is false; every nonzero value (including NaN) is true."""
    ...


def _logical_binary(
    lhs: Tensor | int | float,
    rhs: Tensor | int | float,
    kind: Any,
    *,
    broadcast: bool,
) -> Tensor:
    operands = _prepare_operands(lhs, rhs, broadcast=broadcast)
    return _binary(not_equal(operands.lhs, 0), not_equal(operands.rhs, 0), kind, broadcast=True)


@operation(_mlir.logical_and)
def logical_and(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor: ...


@operation(_mlir.logical_or)
def logical_or(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor: ...


@operation(_mlir.logical_xor)
def logical_xor(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor: ...
