"""MLIR implementations for ssfp_conv operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape, reshape, transpose
from ...ops.creation import full
from ...weights.ssfp import SSFPConv2dWeights, pack_ssfp_conv2d


def lower_ssfp_conv2d(self, x: ir.Value, parameters: SSFPConv2dWeights) -> ir.Value:
    shape = f16_shape(x)
    if len(shape) == 3:
        result = self(reshape(x, (1, *shape)), parameters)
        return reshape(result, tuple(result.type.shape[1:]))
    if len(shape) != 4:
        raise ValueError("SSFP Conv requires CHW/HWC or NCHW/NHWC input")
    if self.layout == "NCHW":
        batch, channels, height, width = shape
    else:
        batch, height, width, channels = shape
    if channels != self.in_channels:
        raise ValueError("SSFP Conv input channels do not match in_channels")
    spatial = tuple(
        (size + 2 * pad - kernel) // step + 1
        for size, pad, kernel, step in zip((height, width), self.padding, self.kernel_size, self.stride)
    )
    if min(spatial) <= 0:
        raise ValueError("SSFP Conv produces an empty spatial dimension")
    weight = pack_ssfp_conv2d(parameters, self.in_channels, self.out_channels, self.kernel_size, self.groups, self.bits)
    if self.layout == "NCHW":
        x = transpose(x, (0, 2, 3, 1))
    packed_channels = (channels + 63) // 64 * 64
    packed_type = ir.RankedTensorType.get(
        (batch, height, width, packed_channels),
        ir.IntegerType.get_signed(self.activation_bits),
        ir.Attribute.parse("#hmcc<ti pack=g32e8>"),
    )
    activation = xh2.BfpCastOp(packed_type, x, ir.Attribute.parse("#hmcc<bfp g32e8>"), axis=-1).result
    result = xh2.Conv2dOp(
        ir.RankedTensorType.get((batch, *spatial, self.out_channels), ir.F16Type.get()),
        activation,
        weight,
        full((self.out_channels,), 0, "float16") if parameters.bias is None else parameters.bias,
        ir.DenseI64ArrayAttr.get(self.stride),
        ir.DenseI64ArrayAttr.get(self.padding),
        ir.DenseI64ArrayAttr.get(self.padding),
        groups=self.groups,
        relu=self.relu,
        bfp=ir.Attribute.parse("#hmcc<bfp g32e8s11>"),
    ).result
    return transpose(result, (0, 3, 1, 2)) if self.layout == "NCHW" else result
