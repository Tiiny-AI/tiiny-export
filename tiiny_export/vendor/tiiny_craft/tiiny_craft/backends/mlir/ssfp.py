"""Compiler weight representation and packing for ssfp."""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from ...weights.ssfp import PackedSSFPProjection, SSFPConv2dWeights, SSFPLinearWeights

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmint

from ...ir.tensor import f16_shape, shape_of


def _transform(value: ir.Value, kind: str, shape: tuple[int, ...], dtype: ir.Type, bits: int | None = None) -> ir.Value:
    return hmint.WeightTransformOp(
        ir.RankedTensorType.get(shape, dtype),
        value,
        ir.Attribute.parse(f"#hmint<quantized_weight_transform_kind {kind}>"),
        weight_bit_width=bits,
    ).result


def pack_ssfp_projection(
    parameters: SSFPLinearWeights,
    in_features: int,
    out_features: int,
    bits: int,
    *,
    experts: int | None = None,
    pack_low_bits: bool = True,
) -> PackedSSFPProjection:
    from ...weights.ssfp import PackedSSFPProjection

    prefix = () if experts is None else (experts,)
    groups, channels = in_features // 64, out_features
    m, s = parameters.mantissa, parameters.scale
    if shape_of(m) != (*prefix, groups, 64, channels) or m.type.element_type != ir.IntegerType.get_signed(8):
        raise ValueError("mantissa must be INT8 [Ci/64,64,Co]")
    if f16_shape(s) != (*prefix, groups, 1, channels):
        raise ValueError("scale must be FP16 [Ci/64,1,Co]")
    bias = parameters.bias
    if bias is not None and f16_shape(bias) != (*prefix, channels):
        raise ValueError("bias must be FP16 [Co]")
    hmint.register_dialect(ir.Context.current)
    weight = _transform(
        m,
        "xh2_pipelined_te_weight_format",
        (*prefix, channels // 32, groups, 64, 32),
        ir.IntegerType.get_signed(8),
        bits,
    )
    if pack_low_bits:
        # Declare the checkpoint bit width explicitly. Otherwise the backend's
        # automatic low-bit compression inspects payloads to guess their width.
        weight = _transform(
            weight,
            "xh2_pipelined_te_low_bit_pack",
            (*prefix, channels // 32, groups, 64, bits * 4),
            ir.IntegerType.get_signed(8),
            bits,
        )
    packed_shape = (*prefix, channels // 32, groups * 32)
    exp = _transform(
        s,
        "ssfp_fp16_scale_to_biased_exponent_uint8",
        tuple(s.type.shape),
        ir.IntegerType.get_unsigned(8),
    )
    exp = _transform(exp, "xh2_pipelined_te_exponent_format", packed_shape, ir.IntegerType.get_unsigned(8), bits)
    scale = _transform(s, "ssfp_fp16_scale_to_payload_uint16", tuple(s.type.shape), ir.IntegerType.get_unsigned(16))
    scale = _transform(scale, "xh2_pipelined_te_scale_format", packed_shape, ir.IntegerType.get_unsigned(16), bits)
    return PackedSSFPProjection(weight, exp, scale, bias)


def pack_ssfp_conv2d(
    parameters: SSFPConv2dWeights,
    in_channels: int,
    out_channels: int,
    kernel_size: tuple[int, int],
    groups: int,
    bits: int,
) -> ir.Value:
    from mlir_hmcc.dialects import hmir, xh2

    from ...ir.tensor import reshape

    kh, kw = kernel_size
    blocks = (in_channels // groups + 63) // 64
    m, s = parameters.mantissa, parameters.scale
    if shape_of(m) != (kh * kw * blocks, 64, out_channels) or m.type.element_type != ir.IntegerType.get_signed(8):
        raise ValueError("SSFP Conv mantissa must be INT8 [Kh*Kw*ceil(Ci/groups/64),64,Co]")
    if f16_shape(s) != (kh * kw * blocks, 1, out_channels):
        raise ValueError("SSFP Conv scale must be FP16 [Kh*Kw*ceil(Ci/groups/64),1,Co]")
    if parameters.bias is not None and f16_shape(parameters.bias) != (out_channels,):
        raise ValueError("SSFP Conv bias must be FP16 [Co]")
    m = reshape(m, (kh, kw, blocks * 64, out_channels))
    s = reshape(s, (kh, kw, blocks, out_channels))
    # The frontend widens full-range SSFP8 before packing (hidden_bit=0).
    if bits == 8:
        hmir.register_dialect(ir.Context.current)
        m = hmir.CastOp(ir.RankedTensorType.get(m.type.shape, ir.IntegerType.get_signed(16)), m).result
    hmint.register_dialect(ir.Context.current)
    exponent = _transform(
        s, "ssfp_fp16_scale_to_biased_exponent_uint8", tuple(s.type.shape), ir.IntegerType.get_unsigned(8)
    )
    scale = _transform(s, "ssfp_fp16_scale_to_payload_uint16", tuple(s.type.shape), ir.IntegerType.get_unsigned(16))
    output = ir.RankedTensorType.get(m.type.shape, m.type.element_type, ir.Attribute.parse("#hmcc<ti pack=g32e8s11>"))
    return xh2.BfpPackOp(output, m, exponent, scale=scale, allow_exp_overwrite_mantissa=False).result
