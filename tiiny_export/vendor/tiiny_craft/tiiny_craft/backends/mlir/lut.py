"""MLIR implementations for lut operator declarations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mlir_hmcc import ir
from mlir_hmcc.dialects import xh2

from ...ir.tensor import f16_shape


if TYPE_CHECKING:
    from ...ops.lut import LUTTable


def lower_lut(self, x: ir.Value, table: LUTTable | ir.Value) -> ir.Value:
    from ...ops.lut import LUTTable

    f16_shape(x)
    packed = table.packed() if isinstance(table, LUTTable) else table
    if f16_shape(packed) != (280,):
        raise ValueError("LUT requires a packed FP16 [280] table")
    return xh2.LutOp(x.type, x, packed).result
