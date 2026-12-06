"""MLIR implementations for binary operator declarations."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import reshape, shape_of


if TYPE_CHECKING:
    from ...ops.binary import _Operands


def _scalar(value: int | float, tensor: ir.Value) -> ir.Value:
    shape = shape_of(tensor)
    element = tensor.type.element_type
    if isinstance(element, ir.IntegerType) and element.is_signed:
        if type(value) is not int:
            raise TypeError("signed integer tensors require Python int constants; float is not truncated")
        limit = 1 << (element.width - 1)
        if not -limit <= value < limit:
            raise ValueError(f"constant {value} is out of range for {element}")
        attribute = ir.IntegerAttr.get(element, value)
    elif isinstance(element, (ir.F16Type, ir.F32Type)):
        try:
            number = float(value)
        except OverflowError as error:
            raise ValueError(f"constant is out of range for {element}") from error
        limit = 65504.0 if isinstance(element, ir.F16Type) else 3.4028234663852886e38
        if not math.isfinite(number) or abs(number) > limit:
            raise ValueError(f"constant must be finite and in range for {element}")
        attribute = ir.FloatAttr.get(element, number)
    else:
        raise ValueError("binary arithmetic requires FP16, FP32 or signed integer tensors")
    hmir.register_dialect(ir.Context.current)
    constant_type = ir.RankedTensorType.get((1,) * len(shape), element)
    return hmir.ConstantOp(constant_type, ir.DenseElementsAttr.get_splat(constant_type, attribute)).result


def _prepare_operands(lhs: ir.Value | int | float, rhs: ir.Value | int | float, *, broadcast: bool) -> _Operands:
    from ...ops.binary import _Operands

    if type(broadcast) is not bool:
        raise TypeError("broadcast must be a bool")
    if not all(isinstance(value, ir.Value) or type(value) in (int, float) for value in (lhs, rhs)):
        raise TypeError("binary operands must be IR tensors or Python int/float constants (not bool)")
    if not isinstance(lhs, ir.Value) and not isinstance(rhs, ir.Value):
        raise TypeError("at least one operand must be an IR tensor to determine dtype")
    if not isinstance(lhs, ir.Value):
        lhs = _scalar(lhs, rhs)
    if not isinstance(rhs, ir.Value):
        rhs = _scalar(rhs, lhs)
    left, right = shape_of(lhs), shape_of(rhs)
    element = lhs.type.element_type
    if element != rhs.type.element_type:
        raise ValueError("binary operands must have identical element types; no implicit dtype promotion")
    if not (
        isinstance(element, ir.F16Type)
        or isinstance(element, ir.F32Type)
        or (isinstance(element, ir.IntegerType) and ir.IntegerType(element).is_signed)
    ):
        raise ValueError("binary arithmetic requires FP16, FP32 or signed integer tensors")
    if not broadcast and lhs.type != rhs.type:
        raise ValueError("binary operands require identical tensor types unless broadcast=True")
    rank = max(len(left), len(right))
    left = (1,) * (rank - len(left)) + left
    right = (1,) * (rank - len(right)) + right
    if any(a != b and a != 1 and b != 1 for a, b in zip(left, right, strict=True)):
        raise ValueError(f"incompatible broadcast shapes: {left} and {right}")
    shape = tuple(max(a, b) for a, b in zip(left, right, strict=True))
    # HMIR broadcasts singleton dimensions but requires equal operand ranks.
    if len(lhs.type.shape) != rank:
        lhs = reshape(lhs, left)
    if len(rhs.type.shape) != rank:
        rhs = reshape(rhs, right)
    hmir.register_dialect(ir.Context.current)
    return _Operands(lhs, rhs, shape)


def _binary(
    lhs: ir.Value | int | float,
    rhs: ir.Value | int | float,
    operation: str,
    *,
    broadcast: bool,
    saturate: bool | None = None,
) -> ir.Value:

    if isinstance(operation, str):
        operation = getattr(hmir.BinaryType, operation)
    operands = _prepare_operands(lhs, rhs, broadcast=broadcast)
    output = ir.RankedTensorType.get(operands.shape, operands.lhs.type.element_type)
    if saturate is None:
        element = operands.lhs.type.element_type
        saturate = element == ir.F16Type.get() or (
            operation != hmir.BinaryType.Div and isinstance(element, ir.IntegerType) and element.width in (8, 16)
        )
    return hmir.BinaryOp(output, operands.lhs, operands.rhs, operation, saturate=saturate).result
