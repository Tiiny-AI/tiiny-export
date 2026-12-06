"""SDK scheduled static attention and grouped-Q top-p sparse attention."""

from __future__ import annotations

from ..backends.mlir import static_attention as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir.static_attention)
def _static_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor,
    *,
    valid_kv_length: Tensor | None = None,
    valid_q_length: Tensor | None = None,
    tiles: tuple[int, int] = (512, 1024),
    prescaled: bool = True,
    head_tile: int | None = None,
    heads: int | None = None,
    width: int | None = None,
    capacity: int | None = None,
) -> Tensor: ...


def static_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor,
    *,
    valid_kv_length: Tensor | None = None,
    valid_q_length: Tensor | None = None,
    tiles: tuple[int, int] = (512, 1024),
    prescaled: bool = True,
    head_tile: int | None = None,
    heads: int | None = None,
    width: int | None = None,
    capacity: int | None = None,
) -> Tensor:
    """Invoke SDK ``static_attention`` with optional runtime Q and KV length bounds.

    When ``valid_kv_length`` is omitted, the full key sequence extent is used.
    When ``valid_q_length`` is omitted, all query positions are computed.
    When ``prescaled=False``, MLIR multiplies ``query`` by ``head_dim**-0.5``
    before lowering to ``tir.static_attention``. ``head_tile`` optionally requests
    1, 2 or 4 heads per tile; HMCC rejects unsupported physical configurations.
    Dense MHA/GQA/MQA infer grouping from Q/K/V: Hq must be divisible by Hkv,
    with contiguous query heads sharing each KV head. No cache is required.
    """
    if len(tiles) != 2 or any(type(tile) is not int or tile <= 0 for tile in tiles):
        raise ValueError("static_attention tiles must be a pair of positive integers")
    if head_tile is not None and (type(head_tile) is not int or head_tile not in (1, 2, 4)):
        raise ValueError("static_attention head_tile must be 1, 2 or 4")
    return _static_attention(
        query,
        key,
        value,
        mask,
        valid_kv_length=valid_kv_length,
        valid_q_length=valid_q_length,
        tiles=(tiles[0], tiles[1]),
        prescaled=prescaled,
        head_tile=head_tile,
        heads=heads,
        width=width,
        capacity=capacity,
    )


@operation(_mlir.grouped_q_top_p_attention)
def _grouped_q_top_p_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor,
    active_length: Tensor,
    requested_p: Tensor,
    *,
    prefix_length: int,
    tiles: tuple[int, int] = (512, 512),
    q_mean: Tensor | None = None,
    k_mean: Tensor | None = None,
    scores: Tensor | None = None,
    head_tile: int | None = None,
    valid_prefix_kv_length: Tensor | None = None,
    valid_prefix_q_length: Tensor | None = None,
) -> Tensor: ...


def grouped_q_top_p_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor,
    active_length: Tensor,
    requested_p: Tensor,
    *,
    prefix_length: int,
    tiles: tuple[int, int] = (512, 512),
    q_mean: Tensor | None = None,
    k_mean: Tensor | None = None,
    scores: Tensor | None = None,
    head_tile: int | None = None,
    valid_prefix_kv_length: Tensor | None = None,
    valid_prefix_q_length: Tensor | None = None,
) -> Tensor:
    """Invoke SDK ``grouped_q_top_p_attention`` with a dense prefix and runtime active length.

    Optional q_mean/k_mean bypass the corresponding full-tensor reductions; scores
    supplies pre-mask logits and cannot be combined with means. Packed K/V needs
    k_mean or scores and uses the SDK physical prefix/video padding contract.
    Optional SI32[1] prefix lengths skip unused whole KV/Q tiles while retaining
    the fixed video origin. Q length requires KV length; mask handles tile tails.
    Routing belongs to HMCC. The Torch reference supports
    only dense ``requested_p >= 1`` (or NaN); validate sparse routing natively.
    """
    if scores is not None and (q_mean is not None or k_mean is not None):
        raise ValueError("scores cannot be combined with q_mean or k_mean")
    if head_tile is not None and (type(head_tile) is not int or head_tile not in (1, 2, 4)):
        raise ValueError("grouped_q_top_p_attention head_tile must be 1, 2 or 4")
    if type(prefix_length) is not int or prefix_length < 0:
        raise ValueError("grouped_q_top_p_attention prefix_length must be a nonnegative integer")
    if valid_prefix_q_length is not None and valid_prefix_kv_length is None:
        raise ValueError("valid_prefix_q_length requires valid_prefix_kv_length")
    if valid_prefix_kv_length is not None and not prefix_length:
        raise ValueError("runtime prefix lengths require a positive prefix_length")
    if len(tiles) != 2 or any(type(tile) is not int or tile <= 0 for tile in tiles):
        raise ValueError("grouped_q_top_p_attention tiles must be a pair of positive integers")
    return _grouped_q_top_p_attention(
        query,
        key,
        value,
        mask,
        active_length,
        requested_p,
        prefix_length=prefix_length,
        tiles=(tiles[0], tiles[1]),
        q_mean=q_mean, k_mean=k_mean, scores=scores,
        head_tile=head_tile,
        valid_prefix_kv_length=valid_prefix_kv_length,
        valid_prefix_q_length=valid_prefix_q_length,
    )
