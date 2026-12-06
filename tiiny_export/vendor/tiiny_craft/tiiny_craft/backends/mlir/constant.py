"""MLIR implementations for constant operator declarations."""

from __future__ import annotations

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...constants import ConstantValue, DerivedConstant
from ...weights.specs import Weight


def constant(value: ConstantValue) -> ir.Value:
    """Materialize a NumPy literal, or resolve an existing IR/SDK constant.

    NumPy supplies the exact shape and dtype, including rank-zero literals.
    Checkpoint payloads should use Weight so graph building remains metadata-only.
    No dtype inference, conversion or implicit checkpoint loading is performed.
    """
    if isinstance(value, Weight):
        import tiiny_ir as tir

        hmir.register_dialect(ir.Context.current)
        return tir.constant(value.name, tir.TensorSpec(value.shape, value.dtype))
    if isinstance(value, ir.Value):
        return value
    if not isinstance(value, np.ndarray):
        raise TypeError("constant requires a NumPy array, IR value or Weight reference")
    if value.size == 0:
        raise ValueError("constant requires a nonempty array")
    if value.dtype not in tuple(np.dtype(name) for name in ("float16", "float32", "int8", "int16", "int32")):
        raise ValueError("constant supports native-endian FP16/FP32 and signed INT8/INT16/INT32")
    element = (
        ir.F16Type.get()
        if value.dtype == np.dtype("float16")
        else ir.F32Type.get()
        if value.dtype == np.dtype("float32")
        else ir.IntegerType.get_signed(value.dtype.itemsize * 8)
    )
    output = ir.RankedTensorType.get(value.shape, element)
    # ascontiguousarray turns a rank-zero array into rank one; restore its shape.
    data = np.ascontiguousarray(value).reshape(value.shape)
    hmir.register_dialect(ir.Context.current)
    return hmir.ConstantOp(output, ir.DenseElementsAttr.get(data, type=output)).result


def derived_constant(declaration: DerivedConstant) -> ir.Value:
    import tiiny_ir as tir

    recipe = declaration.recipe()
    return tir.constant(declaration.name, recipe.source_spec, recipe=recipe)
