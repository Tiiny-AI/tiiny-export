"""Signed-integer bitwise operations and floor division."""

from __future__ import annotations

from ..backends.mlir import integer as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor
from .binary import _Operands


@operation(_mlir._integers)
def _integers(lhs: Tensor | int, rhs: Tensor | int, broadcast: bool) -> _Operands: ...


@operation(_mlir._bitwise)
def _bitwise(lhs: Tensor | int, rhs: Tensor | int, kind: str, broadcast: bool) -> Tensor: ...


def bitwise_and(lhs: Tensor | int, rhs: Tensor | int, *, broadcast: bool = True) -> Tensor:
    return _bitwise(lhs, rhs, "bitwiseand", broadcast)


def bitwise_or(lhs: Tensor | int, rhs: Tensor | int, *, broadcast: bool = True) -> Tensor:
    return _bitwise(lhs, rhs, "bitwiseor", broadcast)


def bitwise_xor(lhs: Tensor | int, rhs: Tensor | int, *, broadcast: bool = True) -> Tensor:
    return _bitwise(lhs, rhs, "bitwisexor", broadcast)


@operation(_mlir.bitwise_not)
def bitwise_not(x: Tensor) -> Tensor: ...


@operation(_mlir.floor_divide)
def floor_divide(lhs: Tensor | int, rhs: Tensor | int, *, broadcast: bool = True) -> Tensor:
    """Integer quotient rounded toward -infinity; require nonzero divisor and representable quotient."""
    ...


class FloorDiv:
    @operation(_mlir.lower_floor_div)
    def __call__(self, lhs: Tensor | int, rhs: Tensor | int) -> Tensor: ...


class BitwiseAnd:
    @operation(_mlir.lower_bitwise_and)
    def __call__(self, lhs: Tensor | int, rhs: Tensor | int) -> Tensor: ...


class BitwiseNot:
    @operation(_mlir.lower_bitwise_not)
    def __call__(self, x: Tensor) -> Tensor: ...


@operation(_mlir.bit_shift)
def bit_shift(x: Tensor, shift: int, direction: str = "right") -> Tensor:
    """Native unsigned Binary shift; counts >= element width produce zero.

    Signed arithmetic shifting is a separate ArithShift contract. This wrapper
    does not reproduce it through sign-fill or rounding compensation.
    """
    ...


class BitShift:
    def __init__(self, direction: str, shift: int) -> None:
        self.direction = direction
        self.shift = shift

    @operation(_mlir.lower_bit_shift)
    def __call__(self, x: Tensor) -> Tensor: ...
