"""MLIR implementations for normalization operator declarations."""

from __future__ import annotations

from math import prod

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape, reshape
from ...weights.specs import Weight, resolve_weight


def lower_rms_norm(self, x: ir.Value, weight: ir.Value | Weight) -> ir.Value:
    weight = resolve_weight(weight)
    shape = f16_shape(x)
    if shape[-1] != self.hidden_size or f16_shape(weight) != (self.hidden_size,):
        raise ValueError("RMSNorm weight must match the final input dimension")
    weight = reshape(weight, (1,) * (len(shape) - 1) + (self.hidden_size,))
    return xh2.RmsNormOp(
        x.type,
        x,
        weight,
        [len(shape) - 1],
        eps=self.eps,
        fp_mode=ir.Attribute.parse("#xh2<rms_norm_fp_mode fp32>"),
        saturate=self.saturate,
    ).result


def _affine(value: ir.Value | Weight | None, shape: tuple[int, ...], default: float) -> ir.Value:
    from mlir_hmcc.dialects import hmir

    if value is not None:
        value = resolve_weight(value)
        if f16_shape(value) != shape:
            raise ValueError(f"affine parameter must have shape {shape}")
        return value
    hmir.register_dialect(ir.Context.current)
    dtype = ir.RankedTensorType.get(shape, ir.F16Type.get())
    attr = ir.DenseElementsAttr.get_splat(dtype, ir.FloatAttr.get(ir.F16Type.get(), default))
    return hmir.ConstantOp(dtype, attr).result


def _norm(
    x: ir.Value,
    weight: ir.Value,
    bias: ir.Value,
    axes: tuple[int, ...],
    eps: float,
    *,
    force_fp32: bool,
    saturate: bool,
) -> ir.Value:
    return xh2.NormOp(
        x.type,
        x,
        weight,
        bias,
        axes,
        ir.Attribute.parse("#xh2<mid_sum_type fp32>"),
        eps=eps,
        force_fp32=int(force_fp32),
        saturate=saturate,
    ).result


def lower_normalization(self, x: ir.Value) -> ir.Value:
    from mlir_hmcc.dialects import hmir

    shape = f16_shape(x)
    sum_dtype = self.sum_dtype or ("fp32" if self.force_fp32 else "fp16")
    fp32_accumulate = sum_dtype == "fp32" if self.p == 1 else self.force_fp32
    if fp32_accumulate and self.eps < 1.0 / 65504:
        raise ValueError("native Normalization uses an FP16 reciprocal; FP32 accumulation requires eps >= 1/65504")
    if not -len(shape) <= self.dim < len(shape):
        raise ValueError("Normalization dim is out of range")
    hmir.register_dialect(ir.Context.current)
    return hmir.NormalizeOp(
        x.type,
        x,
        p=self.p,
        axis=self.dim % len(shape),
        eps=self.eps,
        force_fp32=self.force_fp32,
        sum_dtype=ir.Attribute.parse(f"#hmir<sum_dtype {sum_dtype}>"),
        saturate=self.saturate,
    ).result


def lower_batch_norm(
    self,
    x: ir.Value,
    running_mean: ir.Value | Weight,
    running_var: ir.Value | Weight,
    weight: ir.Value | Weight | None = None,
    bias: ir.Value | Weight | None = None,
) -> ir.Value:
    from mlir_hmcc.dialects import hmir

    from ...ir.tensor import shape_of
    from ...ops.binary import _binary
    from ...ops.tensor import cast

    shape = f16_shape(x)
    if len(shape) < 2 or shape[1] != self.num_features:
        raise ValueError("BatchNorm expects [N,C,...] with C=num_features")
    stats = (resolve_weight(running_mean), resolve_weight(running_var))
    for value in stats:
        if shape_of(value) != (self.num_features,) or value.type.element_type not in (
            ir.F16Type.get(),
            ir.F32Type.get(),
        ):
            raise ValueError("running statistics must be FP16/FP32 vectors of shape [C]")
    affine_shape = (1, self.num_features, *((1,) * (len(shape) - 2)))
    mean, variance = (reshape(cast(v, "float16"), affine_shape) for v in stats)
    w = reshape(cast(_affine(weight, (self.num_features,), 1.0), "float16"), affine_shape)
    b = reshape(cast(_affine(bias, (self.num_features,), 0.0), "float16"), affine_shape)
    denominator = _binary(variance, self.eps, hmir.BinaryType.Add, broadcast=True, saturate=False)
    # Match onnx_cvt_batch_normalization_op, including the FP16 sqrt result.
    root = hmir.UnaryOp(denominator.type, denominator, ir.Attribute.parse("#hmir<unary sqrt>")).result
    centered = _binary(x, mean, hmir.BinaryType.Sub, broadcast=True, saturate=False)
    normalized = _binary(centered, root, hmir.BinaryType.Div, broadcast=True, saturate=False)
    scaled = _binary(normalized, w, hmir.BinaryType.Mul, broadcast=True, saturate=False)
    return _binary(scaled, b, hmir.BinaryType.Add, broadcast=True, saturate=False)


def lower_ada_rms_norm(self, x: ir.Value, weight: ir.Value | Weight) -> ir.Value:
    from ...ir.tensor import transpose
    from ...ops.tensor import _axis

    shape = f16_shape(x)
    axis = _axis(self.reduce_dim, len(shape))
    if shape[axis] != self.hidden_size:
        raise ValueError("AdaRMSNorm hidden_size must match the reduction dimension")
    weight = resolve_weight(weight)
    weight_shape = f16_shape(weight)
    order = (*range(axis), *range(axis + 1, len(shape)), axis)
    target = tuple(shape[d] for d in order)
    if len(weight_shape) > len(shape) or any(
        a not in (1, b) for a, b in zip((1,) * (len(shape) - len(weight_shape)) + weight_shape, target)
    ):
        raise ValueError("AdaRMSNorm weight must broadcast to input with the reduction axis moved last")
    padded_weight_shape = (1,) * (len(shape) - len(weight_shape)) + weight_shape
    if any(size != 1 for size in padded_weight_shape[:-1]):
        raise NotImplementedError("native AdaRMSNorm weight requires singleton non-reduction dimensions")
    if axis != len(shape) - 1:
        x = transpose(x, order)
    weight = reshape(weight, padded_weight_shape)
    result = xh2.RmsNormOp(
        x.type,
        x,
        weight,
        [len(shape) - 1],
        eps=self.eps,
        fp_mode=ir.Attribute.parse("#xh2<rms_norm_fp_mode fp32>"),
        saturate=False,
    ).result
    if axis != len(shape) - 1:
        result = transpose(result, tuple(order.index(d) for d in range(len(shape))))
    return result


def lower_layer_norm(
    self, x: ir.Value, weight: ir.Value | Weight | None = None, bias: ir.Value | Weight | None = None
) -> ir.Value:
    from ...ops.normalization import _affine, _norm

    shape = f16_shape(x)
    normalized = self.normalized_shape
    if len(shape) < len(normalized) or shape[-len(normalized) :] != normalized:
        raise ValueError("LayerNorm normalized_shape must match the trailing input dimensions")
    leading = len(shape) - len(normalized)
    affine_shape = (1,) * leading + normalized
    w = reshape(_affine(weight, normalized, 1.0), affine_shape)
    b = reshape(_affine(bias, normalized, 0.0), affine_shape)
    return _norm(
        x,
        w,
        b,
        tuple(range(leading, len(shape))),
        self.eps,
        force_fp32=self.force_fp32,
        saturate=self.saturate,
    )


def lower_group_norm(
    self, x: ir.Value, weight: ir.Value | Weight | None = None, bias: ir.Value | Weight | None = None
) -> ir.Value:
    from ...ops.normalization import _affine, _norm

    shape = f16_shape(x)
    if len(shape) < 2 or shape[1] != self.num_channels:
        raise ValueError("GroupNorm requires [N,C,...] with C=num_channels")
    grouped = (shape[0], self.num_groups, self.num_channels // self.num_groups, *shape[2:])
    affine_shape = (1, self.num_groups, self.num_channels // self.num_groups, *((1,) * (len(shape) - 2)))
    w = reshape(_affine(weight, (self.num_channels,), 1.0), affine_shape)
    b = reshape(_affine(bias, (self.num_channels,), 0.0), affine_shape)
    result = _norm(
        reshape(x, grouped),
        w,
        b,
        tuple(range(2, len(grouped))),
        self.eps,
        force_fp32=self.force_fp32,
        saturate=self.saturate,
    )
    return reshape(result, shape)


def lower_instance_norm(
    self, x: ir.Value, weight: ir.Value | Weight | None = None, bias: ir.Value | Weight | None = None
) -> ir.Value:
    from ...ops.normalization import _affine, _norm

    shape = f16_shape(x)
    if len(shape) < 3:
        raise ValueError("InstanceNorm requires [N,C,...] spatial dimensions")
    if shape[1] != self.num_features:
        raise ValueError("InstanceNorm requires C=num_features")
    affine_shape = (1, self.num_features, *((1,) * (len(shape) - 2)))
    w = reshape(_affine(weight, (self.num_features,), 1.0), affine_shape)
    b = reshape(_affine(bias, (self.num_features,), 0.0), affine_shape)
    return _norm(
        x,
        w,
        b,
        tuple(range(2, len(shape))),
        self.eps,
        force_fp32=False,
        saturate=self.saturate,
    )


def lower_spatial_instance_norm(
    self, x: ir.Value, weight: ir.Value | Weight | None = None, bias: ir.Value | Weight | None = None
) -> ir.Value:
    from ...ops.normalization import _SpatialInstanceNorm

    shape = f16_shape(x)
    unbatched = len(shape) == self.spatial_rank + 1
    if not unbatched and len(shape) != self.spatial_rank + 2:
        raise ValueError(f"InstanceNorm{self.spatial_rank}d requires channel-first unbatched or batched input")
    if prod(shape[-self.spatial_rank :]) <= 1:
        raise ValueError("InstanceNorm with input statistics requires more than one spatial element")
    value = reshape(x, (1, *shape)) if unbatched else x
    result = super(_SpatialInstanceNorm, self).__call__(value, weight, bias)
    return reshape(result, shape) if unbatched else result


def lower_layer_norm_channel_first(
    self, x: ir.Value, weight: ir.Value | Weight | None = None, bias: ir.Value | Weight | None = None
) -> ir.Value:
    from ...ops.normalization import LayerNormChannelFirst
    from ...ops.tensor_core import transpose

    shape = f16_shape(x)
    if len(shape) not in (3, 4):
        raise ValueError("LayerNormChannelFirst requires rank-three NCL or rank-four NCHW input")
    order = (0, *range(2, len(shape)), 1)
    normalized = super(LayerNormChannelFirst, self).__call__(transpose(x, order), weight, bias)
    return transpose(normalized, tuple(order.index(axis) for axis in range(len(shape))))
