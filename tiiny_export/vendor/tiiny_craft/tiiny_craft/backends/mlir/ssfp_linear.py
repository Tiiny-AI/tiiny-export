"""MLIR implementations for ssfp_linear operator declarations."""

from __future__ import annotations

from math import prod

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmint, xh2

from ...ir.tensor import f16_shape, reshape, shape_of
from ...ops.binary import add
from ...ops.creation import full
from ...ops.tensor import Slice
from ...weights.policy import ActivationQuantization
from ...weights.ssfp import SSFPLinearWeights, _transform, pack_ssfp_projection


def lower_ssfp_linear(self, x: ir.Value, parameters: SSFPLinearWeights) -> ir.Value:
    shape = f16_shape(x)
    if shape[-1] != self.in_features:
        raise ValueError("SSFPLinear expects [...,in_features]")
    native_shape = shape if len(shape) == 3 else (1, prod(shape[:-1]), self.in_features)
    if len(shape) != 3:
        x = reshape(x, native_shape)
    channels = self.out_features
    aligned_channels = (channels + 31) // 32 * 32
    mantissa_shape = shape_of(parameters.mantissa)
    if channels % 32 and (len(mantissa_shape) != 3 or mantissa_shape[-1] != aligned_channels):
        if self.bits == 8:
            raise NotImplementedError(
                "native SSFP8 partial output tiles require 32-aligned quantized operands "
                "or compiler support for splitting file-backed G32E8S11 si16 weights"
            )
        # Linear retains the logical output extent. PipelinedTe infers Co from
        # physical weight tiles and therefore cannot represent a partial tile.
        m, s = parameters.mantissa, parameters.scale
        groups = self.in_features // 64
        if mantissa_shape != (groups, 64, channels) or m.type.element_type != ir.IntegerType.get_signed(8):
            raise ValueError("mantissa must be INT8 [Ci/64,64,Co]")
        if f16_shape(s) != (groups, 1, channels):
            raise ValueError("scale must be FP16 [Ci/64,1,Co]")
        if parameters.bias is not None and f16_shape(parameters.bias) != (channels,):
            raise ValueError("bias must be FP16 [Co]")
        m, s = reshape(m, (self.in_features, channels)), reshape(s, (groups, channels))
        hmint.register_dialect(ir.Context.current)
        exponent = _transform(
            s, "ssfp_fp16_scale_to_biased_exponent_uint8", s.type.shape, ir.IntegerType.get_unsigned(8)
        )
        scale = _transform(s, "ssfp_fp16_scale_to_payload_uint16", s.type.shape, ir.IntegerType.get_unsigned(16))
        weight = xh2.BfpPackOp(
            ir.RankedTensorType.get(m.type.shape, m.type.element_type, ir.Attribute.parse("#hmcc<ti pack=g32e8s11>")),
            m,
            exponent,
            scale=scale,
            allow_exp_overwrite_mantissa=False,
        ).result
        result = xh2.LinearOp(
            ir.RankedTensorType.get((*native_shape[:-1], channels), ir.F16Type.get()),
            ActivationQuantization(bits=self.activation_bits).pack(x),
            weight,
            bias=full((channels,), 0, "float16") if parameters.bias is None else parameters.bias,
            bfp=ir.Attribute.parse("#hmcc<bfp g32e8s11>"),
        ).result
        return result if len(shape) == 3 else reshape(result, (*shape[:-1], channels))
    trailing_bias = None
    if aligned_channels != channels:
        if parameters.bias is not None:
            if f16_shape(parameters.bias) != (channels,):
                raise ValueError("bias must be FP16 [Co]")
            trailing_bias = parameters.bias
        pack_params = SSFPLinearWeights(parameters.mantissa, parameters.scale, bias=None)
    else:
        pack_params = parameters
    packed_weight = pack_ssfp_projection(pack_params, self.in_features, aligned_channels, self.bits)
    bias = packed_weight.bias
    activation = ActivationQuantization(bits=self.activation_bits).pack(x)
    result = xh2.PipelinedTeOp(
        output=ir.RankedTensorType.get((*native_shape[:-1], aligned_channels), ir.F16Type.get()),
        input=activation,
        weight=packed_weight.mantissa,
        weight_exp=packed_weight.exponent,
        weight_scale=packed_weight.scale,
        bias=full((aligned_channels,), 0, "float16") if bias is None else bias,
        saturate=True,
    ).result
    if aligned_channels != channels:
        result = Slice(dim=-1, start=0, stop=channels)(result)
        if trailing_bias is not None:
            result = add(result, trailing_bias)
    return result if len(shape) == 3 else reshape(result, (*shape[:-1], channels))
