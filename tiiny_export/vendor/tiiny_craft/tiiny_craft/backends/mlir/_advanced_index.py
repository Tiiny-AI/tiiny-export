"""MLIR implementations for _advanced_index operator declarations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import shape_of
from ...ops.constant import constant


if TYPE_CHECKING:
    from ...ops._advanced_index import _Index


def _normalize(index: list[int] | list[bool] | ir.Value, size: int) -> _Index:
    from ...ops._advanced_index import _Index

    if isinstance(index, list):
        if not index:
            raise ValueError("GetItem does not support empty outputs")
        if all(type(i) is bool for i in index):
            if len(index) != size:
                raise IndexError("GetItem boolean mask length must match its indexed axis")
            index = [position for position, selected in enumerate(index) if selected]
            if not index:
                raise ValueError("GetItem does not support empty outputs")
        if any(type(i) is not int for i in index):
            raise TypeError("GetItem lists must contain only integers or only booleans")
        if any(not -size <= i < size for i in index):
            raise IndexError("GetItem integer index out of range")
        return _Index(constant(np.asarray([i % size for i in index], dtype=np.int32)), False)
    if not isinstance(index.type, ir.RankedTensorType) or index.type.encoding is not None:
        raise ValueError("GetItem requires an unpacked ranked index tensor")
    if index.type.element_type != ir.IntegerType.get_signed(32):
        raise TypeError("GetItem tensor indices must be INT32")
    scalar = not index.type.shape
    if scalar:
        hmir.register_dialect(ir.Context.current)
        index = hmir.ReshapeOp(ir.RankedTensorType.get((1,), index.type.element_type), index, (1,)).result
    shape_of(index)
    # Runtime bounds remain the caller's responsibility, as for native Gather.
    return _Index(index, scalar)
