"""MLIR implementations for nonfinite operator declarations."""

from __future__ import annotations

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import shape_of
from ...ops.tensor import cast


def _limit(x: ir.Value) -> float | None:
    shape_of(x)
    if x.type.element_type == ir.F16Type.get():
        return 65504.0
    if x.type.element_type == ir.F32Type.get():
        raise NotImplementedError("native nonfinite Unary does not support FP32")
    if isinstance(x.type.element_type, ir.IntegerType):
        return None
    raise ValueError("nonfinite operators require FP16, FP32 or integer tensors")


def _false_like(x: ir.Value) -> ir.Value:
    element = ir.IntegerType.get_signed(8)
    output = ir.RankedTensorType.get(shape_of(x), element)
    hmir.register_dialect(ir.Context.current)
    return hmir.ConstantOp(output, ir.DenseElementsAttr.get_splat(output, ir.IntegerAttr.get(element, 0))).result


def _replacement(value: int | float, x: ir.Value) -> ir.Value:
    element = x.type.element_type
    dtype = np.float16 if element == ir.F16Type.get() else np.float32
    # Match the source's cast, including rounding, signed zero and overflow to Inf.
    with np.errstate(over="ignore", invalid="ignore"):
        rounded = float(np.asarray(value, dtype=dtype))
    output = ir.RankedTensorType.get((1,) * len(shape_of(x)), element)
    hmir.register_dialect(ir.Context.current)
    return hmir.ConstantOp(output, ir.DenseElementsAttr.get_splat(output, ir.FloatAttr.get(element, rounded))).result


def _classify(x: ir.Value, kind: str) -> ir.Value:
    # Unary preserves input dtype; the public predicate ABI uses INT8 masks.
    hmir.register_dialect(ir.Context.current)
    result = hmir.UnaryOp(x.type, x, ir.Attribute.parse(f"#hmir<unary {kind}>")).result
    return cast(result, "int8")


def lower_is_na_n(self, x: ir.Value) -> ir.Value:
    from ...ops.nonfinite import isnan

    return isnan(x)


def lower_is_inf(self, x: ir.Value) -> ir.Value:
    from ...ops.nonfinite import isinf

    return isinf(x, detect_positive=self.detect_positive, detect_negative=self.detect_negative)


def lower_nan_to_num(self, x: ir.Value) -> ir.Value:
    from ...ops.nonfinite import nan_to_num

    return nan_to_num(x, self.nan, self.posinf, self.neginf)
