"""MLIR implementations for grid_sample operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape, transpose


def lower_grid_sample(self, input: ir.Value, grid: ir.Value) -> ir.Value:
    source, coordinates = f16_shape(input), f16_shape(grid)
    if len(source) != 4 or len(coordinates) != 4:
        raise ValueError("GridSample requires NCHW input and [N,Hout,Wout,2] grid; 3D sampling is not implemented")
    if source[0] != coordinates[0] or coordinates[-1] != 2:
        raise ValueError("GridSample requires equal input/grid batch and exactly two grid coordinates")
    input = transpose(input, (0, 2, 3, 1))
    output = ir.RankedTensorType.get((*coordinates[:3], source[1]), ir.F16Type.get())
    result = xh2.GridSampleOp(
        output,
        input,
        grid,
        ir.Attribute.parse(f"#xh2<interpolation_mode {self.mode}>"),
        ir.Attribute.parse(f"#xh2<gridsample_padding_mode {self.padding_mode}>"),
        align_corners=bool(self.align_corners),
        saturate=self.saturate,
    ).result
    return transpose(result, (0, 3, 1, 2))
