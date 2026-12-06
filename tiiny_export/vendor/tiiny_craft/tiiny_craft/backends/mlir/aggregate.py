"""MLIR implementations for aggregate operator declarations."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ops.binary import _binary, _prepare_operands


def _aggregate(values: Sequence[ir.Value], operation: Callable[[ir.Value, ir.Value], ir.Value]) -> ir.Value:
    values = tuple(values)
    if not values or any(not isinstance(value, ir.Value) for value in values):
        raise ValueError("aggregation requires a nonempty sequence of IR tensors")
    _prepare_operands(values[0], values[0], broadcast=False)
    result = values[0]
    for value in values[1:]:
        result = operation(result, value)
    return result


def _sum_add(lhs: ir.Value, rhs: ir.Value) -> ir.Value:
    # HMCC Sum/Mean build their own non-saturating Binary chain.
    return _binary(lhs, rhs, hmir.BinaryType.Add, broadcast=True, saturate=False)


def mean_tensors(values: Sequence[ir.Value]) -> ir.Value:
    from ...ops.aggregate import sum_tensors

    values = tuple(values)
    if not values or not isinstance(values[0], ir.Value):
        raise ValueError("mean requires a nonempty sequence of IR tensors")
    if values[0].type.element_type not in (ir.F16Type.get(), ir.F32Type.get()):
        raise ValueError("Mean requires FP16 or FP32 without implicit integer promotion")
    result = sum_tensors(values)
    return (
        result
        if len(values) == 1
        else _binary(result, len(values), hmir.BinaryType.Div, broadcast=True, saturate=False)
    )


def lower_sum(self, values: Sequence[ir.Value]) -> ir.Value:
    from ...ops.aggregate import sum_tensors

    return sum_tensors(values)


def lower_mean(self, values: Sequence[ir.Value]) -> ir.Value:
    from ...ops.aggregate import mean_tensors

    return mean_tensors(values)


def lower_max(self, values: Sequence[ir.Value]) -> ir.Value:
    from ...ops.aggregate import max_tensors

    return max_tensors(values)


def lower_min(self, values: Sequence[ir.Value]) -> ir.Value:
    from ...ops.aggregate import min_tensors

    return min_tensors(values)


def lower_addcmul(self, x: ir.Value, tensor1: ir.Value, tensor2: ir.Value) -> ir.Value:
    from ...ops.aggregate import addcmul

    return addcmul(x, tensor1, tensor2, self.value)
