"""MLIR implementations for creation operator declarations."""

from __future__ import annotations

import math
from collections.abc import Sequence

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ops.tensor import DType


def full(shape: Sequence[int], value: int | float, dtype: DType = "float32") -> ir.Value:
    """Create a dense splat without materializing a shape-sized host array."""
    shape = tuple(shape)
    if not shape or any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError("full requires nonempty positive static dimensions")
    if type(value) not in (int, float):
        raise TypeError("full value must be a Python int or float")
    if dtype in ("int8", "int16", "int32"):
        width = int(dtype[3:])
        if type(value) is not int or not -(1 << (width - 1)) <= value < 1 << (width - 1):
            raise ValueError("full integer value must be an in-range Python int")
        element = ir.IntegerType.get_signed(width)
        attribute = ir.IntegerAttr.get(element, value)
    elif dtype in ("float16", "float32"):
        element = ir.F16Type.get() if dtype == "float16" else ir.F32Type.get()
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError("full value exceeds output dtype range") from error
        limit = 65504.0 if dtype == "float16" else 3.4028234663852886e38
        if math.isfinite(number) and abs(number) > limit:
            raise ValueError("full value exceeds output dtype range")
        attribute = ir.FloatAttr.get(element, number)
    else:
        raise ValueError("full supports FP16/FP32 and signed INT8/INT16/INT32")
    output = ir.RankedTensorType.get(shape, element)
    hmir.register_dialect(ir.Context.current)
    return hmir.ConstantOp(output, ir.DenseElementsAttr.get_splat(output, attribute)).result


def arange(
    start: int | float,
    end: int | float | None = None,
    step: int | float = 1,
    *,
    dtype: DType | None = None,
) -> ir.Value:
    """Static half-open sequence; integer inference uses INT32 rather than INT64."""
    import numpy as np

    if end is None:
        start, end = 0, start
    for value in (start, end, step):
        if type(value) not in (int, float):
            raise TypeError("arange bounds and step must be static Python int/float values")
        if type(value) is float and not math.isfinite(value):
            raise ValueError("arange bounds and step must be finite")
    if step == 0 or (end - start) * step <= 0:
        raise ValueError("arange requires a nonzero step directed toward a nonempty range")
    integers = all(type(value) is int for value in (start, end, step))
    dtype = dtype or ("int32" if integers else "float32")
    if dtype not in ("float16", "float32", "int8", "int16", "int32"):
        raise ValueError("unsupported arange dtype")
    if dtype.startswith("int"):
        if not integers:
            raise ValueError("integer arange requires integer bounds and step")
        count = len(range(start, end, step))
        limits = np.iinfo(dtype)
        last = start + (count - 1) * step
        if min(start, last) < limits.min or max(start, last) > limits.max:
            raise ValueError("arange values exceed output dtype range")
        # Form values as exact integers before conversion; no FP32 index rounding.
        values = np.fromiter(range(start, end, step), dtype=np.dtype(dtype), count=count)
        element = ir.IntegerType.get_signed(np.dtype(dtype).itemsize * 8)
    else:
        count = len(range(start, end, step)) if integers else math.ceil((end - start) / step)
        with np.errstate(over="ignore", invalid="ignore"):
            values = (float(start) + np.arange(count, dtype=np.float64) * float(step)).astype(dtype)
        if not np.isfinite(values).all():
            raise ValueError("arange values exceed output dtype range")
        element = ir.F16Type.get() if dtype == "float16" else ir.F32Type.get()
    output = ir.RankedTensorType.get((count,), element)
    hmir.register_dialect(ir.Context.current)
    return hmir.ConstantOp(output, ir.DenseElementsAttr.get(values, type=output)).result


def lower_arange(self, start: int | float, end: int | float | None = None, step: int | float = 1) -> ir.Value:
    from ...ops.creation import arange

    return arange(start, end, step, dtype=self.dtype)
