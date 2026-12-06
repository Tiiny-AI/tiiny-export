"""Shared SDK static/sparse attention operations, KV packing, and stage binding helpers."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    Slice,
    Tensor,
    concat,
    full,
    grouped_q_top_p_attention,
    nn,
    pack_hmfp8,
    reduce_mean,
    reshape,
    transpose,
)
from tiiny_craft import static_attention as craft_static_attention
from tiiny_craft.runtime.dispatch import operation, register
from tiiny_export.exporters.common.craft.windowing import BackendKind


def validate_kv_precision(kv_precision: str) -> str:
    """Validate the K/V workspace precision mode shared by windowed attention stages."""
    if kv_precision not in ("float16", "hmfp8"):
        raise ValueError("kv_precision must be float16 or hmfp8")
    return kv_precision


def validate_head_tile(head_tile: int | None) -> int | None:
    """Validate optional static/grouped attention head tile size."""
    if head_tile is not None and (type(head_tile) is not int or head_tile not in (1, 2, 4)):
        raise ValueError("head_tile must be 1, 2 or 4")
    return head_tile


def pack_kv_if_hmfp8(key: Tensor, value: Tensor, *, kv_precision: str) -> tuple[Tensor, Tensor]:
    """Pack K (axis=3) and V (axis=2) as HMFP8 when ``kv_precision == 'hmfp8'``."""
    if kv_precision == "hmfp8":
        return pack_hmfp8(key, axis=3), pack_hmfp8(value, axis=2)
    return key, value


def _lower_packed_kv_cache(
    new: Any,
    cache: Any,
    *,
    valid_length: Any,
    current_length: Any,
    bfp_axis: int,
    floor64: bool = False,
) -> Any:
    from mlir_hmcc.dialects import xh2

    kwargs: dict[str, Any] = {"bfp_axis": bfp_axis}
    if floor64:
        kwargs["old_cache_len_type"] = xh2.KvCacheOldCacheLenType.Floor64
    return xh2.KvCacheOp(cache.type, new, current_length, cache, valid_length, 2, **kwargs).result


@operation(_lower_packed_kv_cache)
def packed_kv_cache(
    new: Tensor,
    cache: Tensor,
    *,
    valid_length: Tensor,
    current_length: Tensor,
    bfp_axis: int,
    floor64: bool = False,
) -> Tensor: ...


@register(packed_kv_cache)
def _torch_packed_kv_cache(
    context: Any,
    new: Any,
    cache: Any,
    *,
    valid_length: Any,
    current_length: Any,
    bfp_axis: int,
    floor64: bool = False,
) -> Any:
    del context, bfp_axis
    start = int(valid_length.reshape(-1)[0].item())
    if floor64:
        start = (start // 64) * 64
    count = int(current_length.reshape(-1)[0].item())
    if start < 0 or count < 0 or start + count > cache.shape[2] or count > new.shape[2]:
        raise ValueError(
            f"packed_kv_cache bounds out of range: start={start}, count={count}, "
            f"new={tuple(new.shape)}, cache={tuple(cache.shape)}"
        )
    if count > 0:
        cache[:, :, start : start + count, :].copy_(new[:, :, :count, :])
    return cache



def qkv_workspace_specs(
    shape: tuple[int, ...],
    *,
    kv_precision: str = "float16",
) -> tuple[tir.TensorSpec, tir.TensorSpec, tir.TensorSpec]:
    """Build native Q/K/V workspace specifications matching ``kv_precision``."""
    validate_kv_precision(kv_precision)
    if kv_precision == "hmfp8":
        return (
            tir.TensorSpec(shape),
            tir.TensorSpec(shape, "int8", packing=tir.Hmfp8Packing(axis=3)),
            tir.TensorSpec(shape, "int8", packing=tir.Hmfp8Packing(axis=2)),
        )
    return (tir.TensorSpec(shape),) * 3


def pack_routing_mean(
    tensor: Tensor,
    *,
    heads: int,
    blocks: int,
    tile: int,
    head_width: int,
) -> Tensor:
    """Reduce a ``[1, H, blocks * tile, D]`` Q/K window into flat ``[blocks * H * D]`` routing means."""
    mean = reduce_mean(reshape(tensor, (1, heads, blocks, tile, head_width)), 3)
    return reshape(transpose(mean, (0, 2, 1, 3)), (blocks * heads * head_width,))


class ClearBlockMeans(nn.Model):
    """Zero-initialize flat block-mean workspaces for windows skipped by active-length gating."""

    def __init__(self, words: int) -> None:
        self.words = words

    def forward(self, trigger: Tensor) -> Tensor:
        del trigger
        return full((self.words,), 0, dtype="float16")


def static_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor,
    length: Tensor,
    *,
    heads: int | None = None,
    width: int | None = None,
    capacity: int | None = None,
    tiles: tuple[int, int] = (512, 1024),
    prescaled: bool = True,
    head_tile: int | None = None,
    active_query: bool = True,
) -> Tensor:
    """Invoke Craft ``static_attention`` with a shared runtime KV/Q length bound."""
    return craft_static_attention(
        query,
        key,
        value,
        mask,
        valid_kv_length=length,
        valid_q_length=length if active_query else None,
        heads=heads,
        width=width,
        capacity=capacity,
        tiles=tiles,
        prescaled=prescaled,
        head_tile=head_tile,
    )


class StaticAttentionStage(nn.Model):
    """Reusable Craft stage invoking SDK ``static_attention`` with runtime length bounds."""

    def __init__(
        self,
        *,
        tiles: tuple[int, int],
        heads: int | None = None,
        width: int | None = None,
        capacity: int | None = None,
        prescaled: bool = True,
        head_tile: int | None = None,
        active_query: bool = True,
    ) -> None:
        self.tiles = tiles
        self.heads = heads
        self.width = width
        self.capacity = capacity
        self.prescaled = prescaled
        self.head_tile = head_tile
        self.active_query = active_query

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor,
        length: Tensor,
    ) -> Tensor:
        return static_attention(
            query,
            key,
            value,
            mask,
            length,
            heads=self.heads,
            width=self.width,
            capacity=self.capacity,
            tiles=self.tiles,
            prescaled=self.prescaled,
            head_tile=self.head_tile,
            active_query=self.active_query,
        )


def bind_static_attention(
    bindings: nn.ModelBindings,
    *,
    tiles: tuple[int, int],
    heads: int | None = None,
    width: int | None = None,
    capacity: int | None = None,
    backend: BackendKind = "binary",
    native_io: bool = True,
    prescaled: bool = True,
    head_tile: int | None = None,
    active_query: bool = True,
) -> tir.Stage:
    """Bind a ``StaticAttentionStage`` with the requested codegen backend and I/O layout mode."""
    stage = bindings.bind_component(
        StaticAttentionStage(
            tiles=tiles,
            heads=heads,
            width=width,
            capacity=capacity,
            prescaled=prescaled,
            head_tile=head_tile,
            active_query=active_query,
        )
    )
    return replace(stage, codegen_backend=backend, native_io=native_io)


class GroupedAttentionStage(nn.Model):
    """Reusable Craft stage invoking SDK ``grouped_q_top_p_attention`` with optional head slicing."""

    def __init__(
        self,
        prefix: int,
        heads: int,
        *,
        tiles: tuple[int, int] = (512, 512),
        head_tile: int | None = None,
        head_group: int | None = 8,
    ) -> None:
        self.prefix = prefix
        self.heads = heads
        self.tiles = tiles
        self.head_tile = head_tile
        self.head_group = head_group

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor,
        active: Tensor,
        requested_p: Tensor,
    ) -> Tensor:
        return self._forward(query, key, value, mask, active, requested_p)

    def _forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor,
        active: Tensor,
        requested_p: Tensor,
        *,
        q_mean: Tensor | None = None,
        k_mean: Tensor | None = None,
        valid_prefix_kv_length: Tensor | None = None,
        valid_prefix_q_length: Tensor | None = None,
    ) -> Tensor:
        if self.head_group is None or self.heads <= self.head_group:
            return grouped_q_top_p_attention(
                query,
                key,
                value,
                mask,
                active,
                requested_p,
                prefix_length=self.prefix,
                tiles=self.tiles,
                q_mean=q_mean,
                k_mean=k_mean,
                head_tile=self.head_tile,
                valid_prefix_kv_length=valid_prefix_kv_length,
                valid_prefix_q_length=valid_prefix_q_length,
            )
        outputs = []
        for start in range(0, self.heads, self.head_group):
            end = min(start + self.head_group, self.heads)
            q, k, v = (Slice(1, start, end)(tensor) for tensor in (query, key, value))
            qm = Slice(1, start, end)(q_mean) if q_mean is not None else None
            km = Slice(1, start, end)(k_mean) if k_mean is not None else None
            outputs.append(
                grouped_q_top_p_attention(
                    q,
                    k,
                    v,
                    mask,
                    active,
                    requested_p,
                    prefix_length=self.prefix,
                    tiles=self.tiles,
                    q_mean=qm,
                    k_mean=km,
                    head_tile=self.head_tile,
                    valid_prefix_kv_length=valid_prefix_kv_length,
                    valid_prefix_q_length=valid_prefix_q_length,
                )
            )
        return outputs[0] if len(outputs) == 1 else concat(outputs, 1)


class MeanGroupedAttentionStage(GroupedAttentionStage):
    """Grouped-Q top-p attention consuming flat projection-emitted ``q_mean`` / ``k_mean`` workspaces."""

    def __init__(
        self,
        *,
        heads: int,
        capacity: int,
        width: int,
        prefix: int = 0,
        tiles: tuple[int, int] = (512, 512),
        head_tile: int | None = None,
        head_group: int | None = None,
    ) -> None:
        super().__init__(prefix, heads, tiles=tiles, head_tile=head_tile, head_group=head_group)
        self.capacity = capacity
        self.width = width

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        mask: Tensor,
        active: Tensor,
        requested_p: Tensor,
        q_mean: Tensor,
        k_mean: Tensor,
    ) -> Tensor:
        qm, km = self._unpack_means(q_mean, k_mean)
        return self._forward(query, key, value, mask, active, requested_p, q_mean=qm, k_mean=km)

    def _unpack_means(self, q_mean: Tensor, k_mean: Tensor) -> tuple[Tensor, Tensor]:
        unpacked = []
        for mean, tile in zip((q_mean, k_mean), self.tiles, strict=True):
            blocks = self.capacity // tile
            grid = reshape(mean, (1, blocks, self.heads, self.width))
            if self.prefix:
                grid = Slice(1, self.prefix // tile, blocks)(grid)
            unpacked.append(transpose(grid, (0, 2, 1, 3)))
        return unpacked[0], unpacked[1]
