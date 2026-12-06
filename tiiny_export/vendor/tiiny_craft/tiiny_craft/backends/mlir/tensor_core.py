"""MLIR implementations for _tensor operator declarations."""

from __future__ import annotations

from collections.abc import Sequence
from math import prod

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2


def shape_of(value: ir.Value) -> tuple[int, ...]:

    if not isinstance(value.type, ir.RankedTensorType):
        raise ValueError("expected a ranked logical tensor")
    shape = tuple(value.type.shape)
    if not shape or any(d <= 0 for d in shape):
        raise ValueError(f"expected positive static tensor dimensions, got {shape}")
    if value.type.encoding is not None:
        raise ValueError("expected an unpacked logical tensor; packed tensors require a separate lowering")
    return shape


def f16_shape(value: ir.Value) -> tuple[int, ...]:
    shape = shape_of(value)

    if value.type.element_type != ir.F16Type.get():
        raise ValueError("expected FP16 logical tensor")
    return shape


def reshape(value: ir.Value, shape: Sequence[int]) -> ir.Value:
    source = shape_of(value)
    shape = tuple(shape)
    if any(type(d) is not int or d <= 0 for d in shape) or prod(shape) != prod(source) or not shape:
        raise ValueError(f"reshape must preserve element count: {source} -> {shape}")

    hmir.register_dialect(ir.Context.current)
    output = ir.RankedTensorType.get(shape, value.type.element_type)
    return hmir.ReshapeOp(output, value, shape).result


def transpose(value: ir.Value, axes: Sequence[int]) -> ir.Value:
    shape = shape_of(value)
    axes = tuple(axes)
    if any(type(i) is not int for i in axes) or sorted(axes) != list(range(len(shape))):
        raise ValueError(f"expected a permutation of {len(shape)} axes, got {axes}")

    hmir.register_dialect(ir.Context.current)
    output = ir.RankedTensorType.get([shape[i] for i in axes], value.type.element_type)
    return hmir.PermuteOp(output, value, axes).result


def silu(value: ir.Value) -> ir.Value:
    """Use the XH2 cached-v2 SiLU LUT, without an intermediate FP16 sigmoid."""

    from ...ops._lut import _moe_silu_table

    f16_shape(value)
    xh2.register_dialect(ir.Context.current)
    return xh2.LutOp(value.type, value, _moe_silu_table()).result
