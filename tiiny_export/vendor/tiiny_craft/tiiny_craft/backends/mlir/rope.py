"""MLIR implementations for rope operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ir.tensor import f16_shape


def lower_ro_pe(self, x: ir.Value, cos: ir.Value, sin: ir.Value) -> ir.Value:
    shape, cosine, sine = (f16_shape(value) for value in (x, cos, sin))
    if len(shape) < 2 or len(cosine) != len(shape) or len(sine) != len(shape):
        raise ValueError("RoPE requires equal ranks >= 2 for input, cos and sin")
    if shape[-1] % 2 or cosine[-1] != shape[-1] or sine != cosine:
        raise ValueError("RoPE requires equal cos/sin shapes and the full even input head width")
    if any(c not in (1, size) for size, c in zip(shape[:-1], cosine[:-1], strict=True)):
        raise ValueError("RoPE cos/sin leading dimensions must broadcast to input")

    hmir.register_dialect(ir.Context.current)
    return hmir.RopeOp(x.type, x, cos, sin).result
