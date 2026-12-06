"""MLIR implementations for conv operator declarations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir, xh2

from ...ir.spatial import _insert_zeros, _pad, _slice
from ...ir.tensor import f16_shape, reshape, transpose
from ...ops._validation import _bias
from ...weights.policy import QuantizationPolicy
from ...weights.precision import HMFP
from ...weights.specs import Weight, resolve_weight
from ...weights.ssfp import SSFPConv2dWeights


def _zero_bias(channels: int) -> ir.Value:
    dtype = ir.RankedTensorType.get((channels,), ir.F16Type.get())
    attr = ir.DenseElementsAttr.get_splat(dtype, ir.FloatAttr.get(ir.F16Type.get(), 0.0))
    return hmir.ConstantOp(dtype, attr).result


def _conv2d(
    x: ir.Value,
    weight: ir.Value,
    bias: ir.Value | None,
    stride: Sequence[int],
    low: Sequence[int],
    high: Sequence[int],
    dilation: Sequence[int],
    groups: int,
    precision: HMFP | None,
    relu: bool = False,
) -> ir.Value:
    n, _, height, width = x.type.shape
    co = weight.type.shape[0]
    for axis, factor in enumerate(dilation, 2):
        weight = _insert_zeros(weight, axis, factor)
    kh, kw = weight.type.shape[2:]
    spatial = [
        (size + lo + hi - kernel) // step + 1
        for size, lo, hi, kernel, step in zip((height, width), low, high, (kh, kw), stride)
    ]
    x = transpose(x, (0, 2, 3, 1))
    weight = transpose(weight, (2, 3, 1, 0))
    bfp = None
    if precision is not None:
        x = precision.pack(x, weight=False, axis=-1)
        weight = precision.pack(weight, weight=True, axis=-2)
        bfp = ir.Attribute.parse("#hmcc<bfp g32e8>")
    output = ir.RankedTensorType.get((n, *spatial, co), ir.F16Type.get())
    result = xh2.Conv2dOp(
        output,
        x,
        weight,
        bias if bias is not None else _zero_bias(co),
        ir.DenseI64ArrayAttr.get(stride),
        ir.DenseI64ArrayAttr.get(low),
        ir.DenseI64ArrayAttr.get(high),
        groups=groups,
        relu=relu,
        bfp=bfp,
    ).result
    return transpose(result, (0, 3, 1, 2))


def _conv_nd(
    x: ir.Value,
    weight: ir.Value,
    bias: ir.Value | None,
    stride: Sequence[int],
    low: Sequence[int],
    high: Sequence[int],
    dilation: Sequence[int],
    groups: int,
    precision: HMFP | None,
    relu: bool = False,
) -> ir.Value:
    rank = len(stride)
    if rank == 1:
        n, ci, length = x.type.shape
        co, wg, kernel = weight.type.shape
        value = _conv2d(
            reshape(x, (n, ci, 1, length)),
            reshape(weight, (co, wg, 1, kernel)),
            bias,
            (1, *stride),
            (0, *low),
            (0, *high),
            (1, *dilation),
            groups,
            precision,
        )
        return reshape(value, (n, co, value.type.shape[-1]))
    if rank == 2:
        return _conv2d(x, weight, bias, stride, low, high, dilation, groups, precision, relu)

    n, ci, depth, height, width = x.type.shape
    co, wg, kd, kh, kw = weight.type.shape
    output_depth = (depth + low[0] + high[0] - dilation[0] * (kd - 1) - 1) // stride[0] + 1
    x = _pad(x, (0, 0, low[0], 0, 0), (0, 0, high[0], 0, 0))
    samples = []
    for offset in range(kd):
        start = offset * dilation[0]
        stop = start + (output_depth - 1) * stride[0] + 1
        sampled = _slice(x, 2, start, stop, stride[0])
        sampled = reshape(transpose(sampled, (0, 2, 1, 3, 4)), (n * output_depth, ci, height, width))
        samples.append(sampled)
    # Match Conv3dToConv2d's depth-major channel concatenation. Grouped depth
    # kernels are rejected at the public boundary because that frontend layout
    # mixes groups; do not silently substitute a different quantization layout.
    folded_shape = (n * output_depth, ci * kd, height, width)
    folded = (
        samples[0]
        if kd == 1
        else hmir.ConcatOp(ir.RankedTensorType.get(folded_shape, ir.F16Type.get()), samples, 1).result
    )
    kernel = reshape(transpose(weight, (0, 2, 1, 3, 4)), (co, kd * wg, kh, kw))
    result = _conv2d(folded, kernel, bias, stride[1:], low[1:], high[1:], dilation[1:], groups, precision)
    result = reshape(result, (n, output_depth, co, *result.type.shape[2:]))
    return transpose(result, (0, 2, 1, 3, 4))


def lower_conv(
    self, x: ir.Value, weight: ir.Value | Weight | SSFPConv2dWeights, bias: ir.Value | Weight | None = None
) -> ir.Value:
    if isinstance(self.precision, QuantizationPolicy):
        if not isinstance(weight, SSFPConv2dWeights) or bias is not None:
            raise TypeError("SSFP Conv requires SSFPConv2dWeights with bias inside the structured parameters")
        return self._ssfp_operator()(x, weight)
    if isinstance(weight, SSFPConv2dWeights):
        raise TypeError("SSFPConv2dWeights require explicit QuantizationPolicy")
    if self.rank == 3:
        if self.groups > 1 and self.kernel_size[0] > 1:
            raise NotImplementedError("grouped Conv3d with kernel_depth>1 requires a corrected frontend channel layout")
    weight = resolve_weight(weight)
    bias = resolve_weight(bias) if bias is not None else None
    shape = f16_shape(x)
    if len(shape) == self.rank + 1:
        result = self(reshape(x, (1, *shape)), weight, bias)
        return reshape(result, tuple(result.type.shape[1:]))
    if len(shape) != self.rank + 2:
        raise ValueError(f"expected rank-{self.rank + 1} or rank-{self.rank + 2} activation")
    channels_last = self.layout == self.layouts[1]
    ci = shape[-1] if channels_last else shape[1]
    weight_channels = (
        (self.in_channels, self.out_channels // self.groups)
        if self.transposed
        else (self.out_channels, self.in_channels // self.groups)
    )
    if ci != self.in_channels or f16_shape(weight) != (*weight_channels, *self.kernel_size):
        raise ValueError(f"expected channels {self.in_channels} and weight {(*weight_channels, *self.kernel_size)}")
    _bias(bias, self.out_channels)
    spatial = shape[1:-1] if channels_last else shape[2:]
    if self.transposed:
        expected = tuple(
            (size - 1) * s - 2 * p + d * (k - 1) + op + 1
            for size, s, p, d, k, op in zip(
                spatial, self.stride, self.padding, self.dilation, self.kernel_size, self.output_padding
            )
        )
    else:
        expected = tuple(
            (size + 2 * p - d * (k - 1) - 1) // s + 1
            for size, s, p, d, k in zip(spatial, self.stride, self.padding, self.dilation, self.kernel_size)
        )
    if min(expected) <= 0:
        raise ValueError("kernel, stride and padding produce a non-positive output size")
    hmir.register_dialect(ir.Context.current)
    if channels_last:
        x = transpose(x, (0, self.rank + 1, *range(1, self.rank + 1)))
    stride, low, high = self.stride, self.padding, self.padding
    if self.transposed:
        # IO... -> grouped OI..., preserving group identity before merging Co.
        weight = reshape(
            weight,
            (self.groups, self.in_channels // self.groups, self.out_channels // self.groups, *self.kernel_size),
        )
        weight = transpose(weight, (0, 2, 1, *range(3, self.rank + 3)))
        weight = reshape(weight, (self.out_channels, self.in_channels // self.groups, *self.kernel_size))
        for axis, kernel in enumerate(self.kernel_size, 2):
            indices = np.arange(kernel - 1, -1, -1, dtype=np.int32)
            index_type = ir.RankedTensorType.get((kernel,), ir.IntegerType.get_signed(32))
            attr = ir.DenseElementsAttr.get(indices, type=index_type)
            reverse = hmir.ConstantOp(attr.type, attr).result
            weight = hmir.GatherOp(weight.type, weight, reverse, axis).result
        low = tuple(d * (k - 1) - p for d, k, p in zip(self.dilation, self.kernel_size, self.padding))
        high = tuple(lo + op for lo, op in zip(low, self.output_padding))
        # Handle negative effective padding explicitly rather than passing it to the TE op.
        for axis, step in enumerate(self.stride, 2):
            x = _insert_zeros(x, axis, step)
        x = _pad(x, (0, 0, *low), (0, 0, *high))
        stride, low, high = (1,) * self.rank, (0,) * self.rank, (0,) * self.rank
    result = _conv_nd(x, weight, bias, stride, low, high, self.dilation, self.groups, self.precision, self.with_relu)
    if tuple(result.type.shape[2:]) != expected:
        raise RuntimeError("internal convolution output shape mismatch")
    return transpose(result, (0, *range(2, self.rank + 2), 1)) if channels_last else result
