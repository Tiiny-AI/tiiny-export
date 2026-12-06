"""MLIR implementations for integer operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ops.binary import _Operands, _prepare_operands, div, mod, sub
from ...ops.comparison import less, not_equal
from ...ops.logical import logical_and, logical_xor
from ...ops.tensor import cast


def _integers(lhs: ir.Value | int, rhs: ir.Value | int, broadcast: bool) -> _Operands:
    operands = _prepare_operands(lhs, rhs, broadcast=broadcast)
    element = operands.lhs.type.element_type
    if not isinstance(element, ir.IntegerType) or not element.is_signed or element.width not in (8, 16, 32):
        raise ValueError("integer operators require signed INT8/16/32")
    return operands


def _bitwise(lhs: ir.Value | int, rhs: ir.Value | int, kind: str, broadcast: bool) -> ir.Value:
    operands = _integers(lhs, rhs, broadcast)
    output = ir.RankedTensorType.get(operands.shape, operands.lhs.type.element_type)
    return hmir.BinaryOp(output, operands.lhs, operands.rhs, ir.Attribute.parse(f"#hmir<binary {kind}>")).result


def bitwise_not(x: ir.Value) -> ir.Value:
    _integers(x, x, False)
    return hmir.UnaryOp(x.type, x, hmir.UnaryFunc.BitwiseNot).result


def floor_divide(lhs: ir.Value | int, rhs: ir.Value | int, *, broadcast: bool = True) -> ir.Value:
    """Integer quotient rounded toward -infinity; require nonzero divisor and representable quotient."""
    operands = _integers(lhs, rhs, broadcast)
    left, right = operands.lhs, operands.rhs
    quotient, remainder = div(left, right), mod(left, right)
    correction = logical_and(not_equal(remainder, 0), logical_xor(less(left, 0), less(right, 0)))
    return sub(quotient, cast(correction, f"int{left.type.element_type.width}"))


def bit_shift(x: ir.Value, shift: int, direction: str = "right") -> ir.Value:
    """Native unsigned Binary shift; counts >= element width produce zero.

    Signed arithmetic shifting is a separate ArithShift contract. This wrapper
    does not reproduce it through sign-fill or rounding compensation.
    """
    if type(shift) is not int or shift < 0:
        raise ValueError("shift must be a nonnegative integer")
    if direction not in ("left", "right"):
        raise ValueError("direction must be left/right")
    tensor = ir.RankedTensorType(x.type)
    element = tensor.element_type
    if not isinstance(element, ir.IntegerType) or not element.is_unsigned or element.width not in (8, 16, 32):
        raise ValueError("native BitShift requires unsigned UINT8/16/32")
    # Oversized counts have the same native result, even if the Python count
    # cannot itself fit the operand dtype.
    count = min(shift, element.width)
    hmir.register_dialect(ir.Context.current)
    scalar_type = ir.RankedTensorType.get((1,) * tensor.rank, element)
    rhs = hmir.ConstantOp(
        scalar_type, ir.DenseElementsAttr.get_splat(scalar_type, ir.IntegerAttr.get(element, count))
    ).result
    kind = hmir.BinaryType.BitShiftLeft if direction == "left" else hmir.BinaryType.BitShiftRight
    return hmir.BinaryOp(x.type, x, rhs, kind, saturate=False).result


def lower_floor_div(self, lhs: ir.Value | int, rhs: ir.Value | int) -> ir.Value:
    from ...ops.integer import floor_divide

    return floor_divide(lhs, rhs)


def lower_bitwise_and(self, lhs: ir.Value | int, rhs: ir.Value | int) -> ir.Value:
    from ...ops.integer import bitwise_and

    return bitwise_and(lhs, rhs)


def lower_bitwise_not(self, x: ir.Value) -> ir.Value:
    from ...ops.integer import bitwise_not

    return bitwise_not(x)


def lower_bit_shift(self, x: ir.Value) -> ir.Value:
    from ...ops.integer import bit_shift

    return bit_shift(x, self.shift, self.direction)
