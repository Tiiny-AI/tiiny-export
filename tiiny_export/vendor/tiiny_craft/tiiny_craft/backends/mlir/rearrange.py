"""MLIR lowering of rearrange operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir

from ...ir.tensor import reshape, shape_of, transpose


def lower_reshape(self, x: ir.Value) -> ir.Value:
    return reshape(x, self.shape)


def lower_transpose(self, x: ir.Value) -> ir.Value:
    return transpose(x, self.axes)


def lower_flatten(self, x: ir.Value) -> ir.Value:
    from ...ops.rearrange import flatten

    return flatten(x, self.start_dim, self.end_dim)


def lower_squeeze(self, x: ir.Value) -> ir.Value:
    from ...ops.rearrange import squeeze

    return squeeze(x, self.dim)


def lower_unsqueeze(self, x: ir.Value) -> ir.Value:
    from ...ops.rearrange import unsqueeze

    return unsqueeze(x, self.dim)


def lower_depth_to_space(self, x: ir.Value) -> ir.Value:
    shape = shape_of(x)
    if len(shape) != 4:
        raise ValueError("DepthToSpace requires NCHW rank-4 input")
    n, channels, height, width = shape
    block = self.blocksize
    if channels % (block * block):
        raise ValueError("channels must be divisible by blocksize squared")
    channels //= block * block
    if self.mode == "DCR":
        value = reshape(x, (n, block, block, channels, height, width))
        value = transpose(value, (0, 3, 4, 1, 5, 2))
    else:
        value = reshape(x, (n, channels, block, block, height, width))
        value = transpose(value, (0, 1, 4, 2, 5, 3))
    return reshape(value, (n, channels, height * block, width * block))


def lower_space_to_depth(self, x: ir.Value) -> ir.Value:
    shape = shape_of(x)
    if len(shape) != 4:
        raise ValueError("SpaceToDepth requires NCHW rank-4 input")
    n, channels, height, width = shape
    block = self.blocksize
    if height % block or width % block:
        raise ValueError("spatial dimensions must be divisible by blocksize")
    value = reshape(x, (n, channels, height // block, block, width // block, block))
    axes = (0, 3, 5, 1, 2, 4) if self.mode == "DCR" else (0, 1, 3, 5, 2, 4)
    return reshape(transpose(value, axes), (n, channels * block * block, height // block, width // block))


def lower_roll(self, x: ir.Value) -> ir.Value:
    from ...ops.rearrange import roll

    return roll(x, self.shifts, self.dims)
