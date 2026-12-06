"""MLIR implementations for pooling operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import f16_shape, reshape, transpose
from ...ops.reduction import reduce_max, reduce_mean


def lower_pool2d(self, x: ir.Value) -> ir.Value:
    shape = f16_shape(x)
    if len(shape) == 3:
        result = self(reshape(x, (1, *shape)))
        return reshape(result, tuple(result.type.shape[1:]))
    if len(shape) != 4:
        raise ValueError("pooling requires CHW or NCHW input")
    dilation = getattr(self, "dilation", (1, 1))
    output = []
    for size, k, s, p, d in zip(shape[2:], self.kernel_size, self.stride, self.padding, dilation):
        length = (size + 2 * p - d * (k - 1) - 1 + (s - 1 if self.ceil_mode else 0)) // s + 1
        if self.ceil_mode and (length - 1) * s >= size + p:
            length -= 1
        if length <= 0:
            raise ValueError("pooling produces an empty dimension")
        output.append(length)
    hmir.register_dialect(ir.Context.current)
    value = transpose(x, (0, 2, 3, 1))
    result = hmir.Pool2dOp(
        ir.RankedTensorType.get((shape[0], *output, shape[1]), ir.F16Type.get()),
        value,
        ir.Attribute.parse(f"#hmir<pool {self.kind}>"),
        ir.DenseI64ArrayAttr.get(self.kernel_size),
        ir.DenseI64ArrayAttr.get(self.stride),
        ir.DenseI64ArrayAttr.get(dilation),
        ir.DenseI64ArrayAttr.get(self.padding),
        ir.DenseI64ArrayAttr.get(self.padding),
        count_include_pad=getattr(self, "count_include_pad", False),
        ceil_mode=self.ceil_mode,
        saturate=self.saturate,
    ).result
    return transpose(result, (0, 3, 1, 2))


def lower_adaptive_pool2d(self, x: ir.Value) -> ir.Value:
    from ...ops.pooling import AvgPool2d, MaxPool2d

    shape = f16_shape(x)
    if len(shape) == 3:
        result = self(reshape(x, (1, *shape)))
        return reshape(result, tuple(result.type.shape[1:]))
    if len(shape) != 4:
        raise ValueError("adaptive pooling requires CHW or NCHW input")
    height, width = shape[2:]
    oh, ow = (
        original if requested is None else requested
        for original, requested in zip((height, width), self.output_size, strict=True)
    )
    reduction = reduce_mean if self.kind == "average" else reduce_max
    if (oh, ow) == (1, 1):
        return reduction(x, (2, 3), keepdim=True)
    if height % oh == 0 and width % ow == 0:
        pool = AvgPool2d if self.kind == "average" else MaxPool2d
        return pool((height // oh, width // ow))(x)
    raise NotImplementedError(
        "adaptive pooling requires output dimensions dividing input dimensions; "
        "nonuniform windows have no supported frontend lowering"
    )


def lower_global_average_pool(self, x: ir.Value) -> ir.Value:
    shape = f16_shape(x)
    if len(shape) < 3:
        raise ValueError("global pooling requires [N,C,...] spatial dimensions")
    return reduce_mean(x, tuple(range(2, len(shape))), keepdim=True)


def lower_global_max_pool(self, x: ir.Value) -> ir.Value:
    shape = f16_shape(x)
    if len(shape) < 3:
        raise ValueError("global pooling requires [N,C,...] spatial dimensions")
    return reduce_max(x, tuple(range(2, len(shape))), keepdim=True)
