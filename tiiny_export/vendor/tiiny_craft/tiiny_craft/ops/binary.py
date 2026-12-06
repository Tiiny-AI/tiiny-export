"""Elementwise arithmetic with automatic static broadcasting and no dtype promotion."""

from __future__ import annotations

from dataclasses import dataclass

from ..backends.mlir import binary as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir._scalar)
def _scalar(value: int | float, tensor: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class _Operands:
    lhs: Tensor
    rhs: Tensor
    shape: tuple[int, ...]


@operation(_mlir._prepare_operands)
def _prepare_operands(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool) -> _Operands: ...


@operation(_mlir._binary)
def _binary(
    lhs: Tensor | int | float,
    rhs: Tensor | int | float,
    operation: str,
    *,
    broadcast: bool,
    saturate: bool | None = None,
) -> Tensor: ...


def add(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    """Elementwise addition; infer trailing-dimension broadcasting from static shapes."""
    return _binary(lhs, rhs, "Add", broadcast=broadcast)


def sub(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    """Elementwise lhs - rhs, with scalar constants converted to the tensor dtype."""
    return _binary(lhs, rhs, "Sub", broadcast=broadcast)


def mul(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    """Elementwise multiplication."""
    return _binary(lhs, rhs, "Mul", broadcast=broadcast)


def div(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    """Native division; signed integer division truncates toward zero. Require nonzero rhs."""
    return _binary(lhs, rhs, "Div", broadcast=broadcast)


def mod(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    """Native remainder; require nonzero rhs.

    Floating nonzero remainders have the divisor's sign (Python/NumPy remainder).
    Signed integer remainders have the dividend's sign (C/C++ remainder).
    Special values and signed zero follow the backend; no corrective graph is inserted.
    """
    return _binary(lhs, rhs, "Mod", broadcast=broadcast)


def maximum(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    """Elementwise maximum, with static broadcasting and tensor-typed scalar constants."""
    return _binary(lhs, rhs, "Max", broadcast=broadcast)


def minimum(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    """Elementwise minimum, with static broadcasting and tensor-typed scalar constants."""
    return _binary(lhs, rhs, "Min", broadcast=broadcast)
