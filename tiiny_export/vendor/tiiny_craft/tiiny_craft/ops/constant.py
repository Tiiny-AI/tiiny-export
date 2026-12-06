"""Explicit graph literals and SDK-owned external constant references."""

from __future__ import annotations

from ..backends.mlir import constant as _mlir
from ..constants import Constant, ConstantValue, DerivedConstant
from ..runtime.dispatch import operation
from ..types import Tensor


__all__ = ["Constant", "constant"]


@operation(_mlir.constant)
def constant(value: ConstantValue) -> Tensor:
    """Declare a literal or external constant, including rank-zero NumPy arrays.

    MLIR preserves the declared shape/dtype without reading checkpoint payloads.
    Torch materializes values using the Session device and floating dtype.
    """
    ...


@operation(_mlir.derived_constant)
def derived_constant(declaration: DerivedConstant) -> Tensor:
    """Capture a recipe, or materialize it on first Torch execution."""
    ...
