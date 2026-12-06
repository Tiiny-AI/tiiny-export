"""MLIR implementations for masked_softmax operator declarations."""

from __future__ import annotations

from mlir_hmcc import ir

from ...ops.creation import full
from ...ops.softmax import _native_softmax


def masked_softmax(
    x: ir.Value,
    past_kv_length: ir.Value | int,
    dim: int = -1,
    *,
    sinks: ir.Value | None = None,
    saturate: bool = False,
) -> ir.Value:
    """Causal native Softmax with one shared nonnegative history length.

    The caller guarantees history plus query length fits the key capacity.
    Segmented lengths and sliding windows are not this IR's ABI.
    """

    if type(past_kv_length) is int:
        if not 0 <= past_kv_length < 2**31:
            raise ValueError("history must be a nonnegative INT32 value")
        past_kv_length = full((1,), past_kv_length, "int32")
    if not isinstance(past_kv_length, ir.Value):
        raise TypeError("past_kv_length must be an IR value or Python int")
    return _native_softmax(x, dim, history=past_kv_length, sink=sinks, saturate=saturate)


def lower_masked_softmax(self, x: ir.Value, past_kv_length: ir.Value | int) -> ir.Value:
    from ...ops.masked_softmax import masked_softmax

    return masked_softmax(x, past_kv_length, self.dim, saturate=self.saturate)


def lower_sinks_masked_softmax(
    self, x: ir.Value, past_kv_length: ir.Value | int, sinks: ir.Value | None = None
) -> ir.Value:
    from ...ops.masked_softmax import masked_softmax

    return masked_softmax(x, past_kv_length, self.dim, sinks=sinks, saturate=self.saturate)
