"""Semantic slicing, padding and zero insertion shared by spatial operators."""

from collections.abc import Sequence

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ops.tensor_core import reshape, shape_of


def _slice(value: ir.Value, axis: int, start: int, stop: int, step: int = 1) -> ir.Value:
    shape = list(shape_of(value))
    starts, ends, steps = [0] * len(shape), list(shape), [1] * len(shape)
    starts[axis], ends[axis], steps[axis] = start, stop, step
    shape[axis] = len(range(start, stop, step))
    if shape[axis] <= 0:
        raise ValueError("spatial lowering produced an empty slice")
    output = ir.RankedTensorType.get(shape, value.type.element_type)
    return hmir.SliceOp(output, value, starts, ends, steps).result


def _pad(value: ir.Value, low: Sequence[int], high: Sequence[int]) -> ir.Value:
    """Pad positive sides before cropping negative sides, including all-zero outputs."""
    original = shape_of(value)
    if any(s + lo + hi <= 0 for s, lo, hi in zip(original, low, high)):
        raise ValueError("padding/cropping produces a non-positive tensor dimension")
    positive_low, positive_high = [max(0, p) for p in low], [max(0, p) for p in high]
    if any(positive_low) or any(positive_high):
        padded = [s + lo + hi for s, lo, hi in zip(original, positive_low, positive_high)]
        output = ir.RankedTensorType.get(padded, value.type.element_type)
        value = hmir.PadOp(output, value, positive_low, positive_high, 0).result
    for axis, (lo, hi) in enumerate(zip(low, high)):
        if lo < 0 or hi < 0:
            value = _slice(value, axis, max(0, -lo), value.type.shape[axis] - max(0, -hi))
    return value


def _insert_zeros(value: ir.Value, axis: int, factor: int) -> ir.Value:
    if factor == 1 or value.type.shape[axis] == 1:
        return value
    shape = list(shape_of(value))
    expanded = shape[: axis + 1] + [1] + shape[axis + 1 :]
    value = reshape(value, expanded)
    high = [0] * len(expanded)
    high[axis + 1] = factor - 1
    value = _pad(value, [0] * len(expanded), high)
    stretched = list(shape)
    stretched[axis] *= factor
    value = reshape(value, stretched)
    return _slice(value, axis, 0, (shape[axis] - 1) * factor + 1)
