"""Intermediate layout constraints, folded by HMCC before command generation."""

from mlir_hmcc import ir
from mlir_hmcc.dialects import hmint


def preserve_layout(x: ir.Value, *, layout: str | None) -> ir.Value:
    hmint.register_dialect(ir.Context.current)
    return hmint.PseudoOp(
        [x.type],
        [x],
        cycles=1,
        layout_str="" if layout is None else f"{layout} {layout}",
    ).results[0]
