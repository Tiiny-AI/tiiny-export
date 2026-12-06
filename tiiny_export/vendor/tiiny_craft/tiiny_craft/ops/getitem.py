"""Static and integer tensor indexing without host tensor reads."""

from __future__ import annotations

from types import EllipsisType
from typing import TypeAlias

from ..backends.mlir import getitem as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


IndexPart: TypeAlias = int | slice | EllipsisType | None | list[int] | list[bool] | Tensor
TensorIndex: TypeAlias = IndexPart | tuple[IndexPart, ...]


@operation(_mlir.getitem)
def getitem(x: Tensor, index: TensorIndex) -> Tensor:
    """Basic indexing with static integers, positive slices, ellipsis and new axes.

    INT32 tensors, integer lists or static boolean lists can mix with basic indexing. Runtime
    indices must lie in [-size,size); duplicates and negative indices are valid.
    Index tensors broadcast together. Static boolean lists select one axis and
    must match its length. Runtime boolean masks and empty/scalar outputs are
    unsupported.
    """
    ...


class GetItem:
    @operation(_mlir.lower_get_item)
    def __call__(self, x: Tensor, index: TensorIndex) -> Tensor: ...
