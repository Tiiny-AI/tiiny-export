"""MLIR lowering for SDK scheduled static and grouped-Q top-p attention."""

from __future__ import annotations

from typing import Any

import numpy as np
import tiiny_ir as tir
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from ...ops._lut import _softmax_exp_table


def _softmax_exp_lut() -> np.ndarray:
    return np.asarray(ir.DenseElementsAttr(_softmax_exp_table().owner.attributes["value"]))


def static_attention(
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    mask: ir.Value,
    *,
    valid_kv_length: ir.Value | None = None,
    valid_q_length: ir.Value | None = None,
    tiles: tuple[int, int] = (512, 1024),
    prescaled: bool = True,
    head_tile: int | None = None,
    heads: int | None = None,
    width: int | None = None,
    capacity: int | None = None,
) -> ir.Value:
    del heads, width, capacity
    if not prescaled:
        hmir.register_dialect(ir.Context.current)
        head_dim = ir.RankedTensorType(query.type).shape[-1]
        scale = ir.DenseElementsAttr.get(np.full((1, 1, 1, 1), head_dim**-0.5, np.float16))
        constant = ir.Operation.create("hmir.constant", results=[scale.type], attributes={"value": scale}).result
        query = hmir.BinaryOp(query.type, query, constant, hmir.BinaryType.Mul, saturate=False).result
    if valid_kv_length is None:
        hmir.register_dialect(ir.Context.current)
        count_type = ir.RankedTensorType.get((1,), ir.IntegerType.get_signed(32))
        kv_extent = ir.RankedTensorType(key.type).shape[2]
        count = ir.DenseElementsAttr.get(np.array([kv_extent], dtype=np.int32), type=count_type)
        valid_kv_length = ir.Operation.create("hmir.constant", results=[count_type], attributes={"value": count}).result
    kwargs: dict[str, Any] = dict(
        exp_lut=_softmax_exp_lut(),
        query_tile=tiles[0],
        kv_tile=tiles[1],
        attention_mask=mask,
        valid_kv_length=valid_kv_length,
    )
    if valid_q_length is not None:
        kwargs["valid_q_length"] = valid_q_length
    if head_tile is not None:
        kwargs["head_tile"] = head_tile
    return tir.static_attention(query, key, value, **kwargs)


def grouped_q_top_p_attention(
    query: ir.Value,
    key: ir.Value,
    value: ir.Value,
    mask: ir.Value,
    active_length: ir.Value,
    requested_p: ir.Value,
    *,
    prefix_length: int,
    tiles: tuple[int, int] = (512, 512),
    q_mean: ir.Value | None = None,
    k_mean: ir.Value | None = None,
    scores: ir.Value | None = None,
    head_tile: int | None = None,
    valid_prefix_kv_length: ir.Value | None = None,
    valid_prefix_q_length: ir.Value | None = None,
) -> ir.Value:
    hmir.register_dialect(ir.Context.current)
    video_length = active_length
    if prefix_length:
        count_type = ir.RankedTensorType.get((1,), ir.IntegerType.get_signed(32))
        offset = ir.DenseElementsAttr.get(np.array([prefix_length], dtype=np.int32), type=count_type)
        constant = ir.Operation.create("hmir.constant", results=[count_type], attributes={"value": offset}).result
        video_length = hmir.BinaryOp(count_type, active_length, constant, hmir.BinaryType.Sub, saturate=False).result
    return tir.grouped_q_top_p_attention(
        query,
        key,
        value,
        exp_lut=_softmax_exp_lut(),
        requested_p=requested_p,
        attention_mask=mask,
        prefix_length=prefix_length,
        query_block_size=tiles[0],
        kv_block_size=tiles[1],
        valid_video_q_length=video_length,
        q_mean=q_mean, k_mean=k_mean, scores=scores,
        head_tile=head_tile,
        valid_prefix_kv_length=valid_prefix_kv_length,
        valid_prefix_q_length=valid_prefix_q_length,
    )
