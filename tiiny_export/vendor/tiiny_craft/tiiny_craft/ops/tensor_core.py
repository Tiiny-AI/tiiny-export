"""Static logical tensor helpers, evaluated inside the caller's insertion point."""

from __future__ import annotations

from collections.abc import Sequence

from ..backends.mlir import tensor_core as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir.shape_of)
def shape_of(value: Tensor) -> tuple[int, ...]: ...


@operation(_mlir.f16_shape)
def f16_shape(value: Tensor) -> tuple[int, ...]: ...


@operation(_mlir.reshape)
def reshape(value: Tensor, shape: Sequence[int]) -> Tensor: ...


@operation(_mlir.transpose)
def transpose(value: Tensor, axes: Sequence[int]) -> Tensor: ...


def add(lhs: Tensor | int | float, rhs: Tensor | int | float, *, broadcast: bool = True) -> Tensor:
    """Compatibility entry point; arithmetic operators live in ops.binary."""
    from .binary import add as binary_add

    return binary_add(lhs, rhs, broadcast=broadcast)


@operation(_mlir.silu)
def silu(value: Tensor) -> Tensor:
    """Use the XH2 cached-v2 SiLU LUT, without an intermediate FP16 sigmoid."""
    ...
