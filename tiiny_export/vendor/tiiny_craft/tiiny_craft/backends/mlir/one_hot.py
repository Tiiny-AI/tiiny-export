"""MLIR implementations for one_hot operator declarations."""

from __future__ import annotations

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import reshape, shape_of
from ...ops.binary import _binary
from ...ops.comparison import equal
from ...ops.tensor import DType, _axis, cast


def one_hot(indices: ir.Value, num_classes: int, *, axis: int = -1, dtype: DType = "int32") -> ir.Value:
    """Encode [-num_classes, num_classes) indices using frontend negative indexing.

    Out-of-range entries produce zeros. No runtime bounds exception is emitted. INT64 output and
    data-dependent class-count inference are not supported by this static ABI.
    """
    if type(num_classes) is not int or not 0 < num_classes <= 2**31 - 1:
        raise ValueError("one_hot num_classes must be a positive static INT32-range integer")
    shape = shape_of(indices)
    if indices.type.element_type != ir.IntegerType.get_signed(32):
        raise TypeError("one_hot indices must be signed INT32")
    if dtype not in ("float16", "float32", "int8", "int16", "int32"):
        raise ValueError("one_hot output dtype must be FP16/FP32 or signed INT8/16/32")
    position = _axis(axis, len(shape) + 1)
    expanded = reshape(indices, (*shape[:position], 1, *shape[position:]))
    label_shape = (1,) * position + (num_classes,) + (1,) * (len(shape) - position)
    label_type = ir.RankedTensorType.get(label_shape, ir.IntegerType.get_signed(32))
    hmir.register_dialect(ir.Context.current)
    labels = hmir.ConstantOp(
        label_type,
        ir.DenseElementsAttr.get(np.arange(num_classes, dtype=np.int32).reshape(label_shape), type=label_type),
    ).result
    negative_labels = hmir.ConstantOp(
        label_type,
        ir.DenseElementsAttr.get(
            np.arange(-num_classes, 0, dtype=np.int32).reshape(label_shape),
            type=label_type,
        ),
    ).result
    # onnx_cvt_one_hot_op compares both ranges and adds the disjoint INT8 masks.
    mask = _binary(
        equal(expanded, labels),
        equal(expanded, negative_labels),
        hmir.BinaryType.Add,
        broadcast=False,
        saturate=False,
    )
    # Fixed off/on values 0/1 need only a numeric cast, not the frontend's
    # general bit-pattern selection and affine transform for custom values.
    return cast(mask, dtype)


def lower_one_hot(self, indices: ir.Value) -> ir.Value:
    from ...ops.one_hot import one_hot

    return one_hot(indices, self.num_classes, axis=self.axis, dtype=self.dtype)
