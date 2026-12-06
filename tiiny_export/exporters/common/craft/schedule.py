"""Reusable Craft graph scheduling helpers for windowed and double-buffered layers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import tiiny_ir as tir

from tiiny_craft import Slice, Tensor, add, concat, nn


class CopyHidden(nn.Model):
    """Identity copy stage used to populate a double-buffered workspace window."""

    def forward(self, hidden: Tensor) -> Tensor:
        return add(hidden, 0.0)


def copy_windowed_prefix(
    builder: tir.GraphBuilder,
    copy_stage: tir.Stage,
    source: Any,
    target: Any,
    active_tokens: Any,
    *,
    capacity: int,
    window_size: int,
    window_shape: tuple[int, ...],
    axis: int = 1,
) -> None:
    """Copy the active token prefix window-by-window into ``target``."""
    with builder.loop(active_tokens, capacity=capacity // window_size, tile=window_size) as window:
        src = builder.view(source, window_shape, axis=axis, index=window)
        dst = builder.view(target, window_shape, axis=axis, index=window)
        builder.call(copy_stage, src, outputs=(dst,))


def append_ping_pong_layers(
    builder: tir.GraphBuilder,
    layer_range: tuple[int, int],
    state: Any,
    residual: Any,
    emit_layer: Callable[[Any, Any, Sequence[int], Any], None],
) -> Any:
    """Emit a double-buffered 2-layer unrolled loop (plus odd tail) and return the final buffer.

    Even layers read ``state`` and write ``residual``; odd layers read ``residual``
    and write ``state``, avoiding input/output aliasing across looped layers without
    extra full-buffer copies.
    """
    start, end = layer_range
    pairs = (end - start) // 2
    if pairs:
        with builder.loop(pairs) as layer:
            emit_layer(state, residual, range(start, start + pairs * 2, 2), layer)
            emit_layer(residual, state, range(start + 1, start + pairs * 2, 2), layer)
    result = state
    if (end - start) % 2:
        with builder.loop(1) as layer:
            emit_layer(state, residual, (end - 1,), layer)
        result = residual
    return result


def chunked_prefill_cursors(window: int) -> tuple[tir.CppScalar, tir.CppScalar, tir.CppScalar]:
    """Return ``(reset, count, advance)`` scalar helpers for chunked active-length prefill."""
    if type(window) is not int or window <= 0:
        raise ValueError("chunked prefill window must be a positive integer")
    reset = tir.CppScalar(("length",), "return 0;", py_fn=lambda length: 0)
    count = tir.CppScalar(
        ("length", "offset"),
        f"return (length - offset < {window}) ? length - offset : {window};",
        py_fn=lambda length, offset: min(length - offset, window),
    )
    advance = tir.CppScalar(("offset",), f"return offset + {window};", py_fn=lambda offset: offset + window)
    return reset, count, advance


def tile_sequence_op(
    tensor: Tensor,
    length: int,
    tile_size: int | None,
    fn: Callable[[Tensor], Tensor],
    *,
    axis: int = 1,
) -> Tensor:
    """Apply ``fn`` across contiguous tiles of ``tensor`` along ``axis``; unsplit when ``tile_size is None``."""
    size = length if tile_size is None else tile_size
    if size >= length:
        return fn(tensor)
    pieces = []
    for start in range(0, length, size):
        stop = min(start + size, length)
        chunk = tensor if start == 0 and stop == length else Slice(axis, start, stop)(tensor)
        pieces.append(fn(chunk))
    return pieces[0] if len(pieces) == 1 else concat(pieces, axis)
