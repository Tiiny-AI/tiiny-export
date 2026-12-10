"""MiniMax H3 Image Qwen3-VL vision encoder with 72->128 head padding and 3 DeepStack taps."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    gelu,
    mul,
    nn,
    reduce_sum,
    reshape,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.graph import GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    depth: int = 27
    in_channels: int = 3
    temporal_patch_size: int = 2
    patch_size: int = 16
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 5120
    deepstack_visual_indexes: tuple[int, ...] = (8, 16, 24)
    layer_norm_eps: float = 1e-6

    @classmethod
    def from_dict(cls, data: dict) -> VisionConfig:
        vis = data.get("vision_config", data)
        values = {name: vis[name] for name in cls.__dataclass_fields__ if name in vis and vis[name] is not None}
        if "deepstack_visual_indexes" in values:
            values["deepstack_visual_indexes"] = tuple(int(v) for v in values["deepstack_visual_indexes"])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_heads,
                self.depth,
                self.in_channels,
                self.temporal_patch_size,
                self.patch_size,
                self.spatial_merge_size,
                self.num_position_embeddings,
                self.out_hidden_size,
            )
            <= 0
        ):
            raise ValueError("MiniMax H3 Image vision dimensions must be positive")
        if self.hidden_size % self.num_heads:
            raise ValueError("vision hidden_size must be divisible by num_heads")
        if self.source_head_dim % 2:
            raise ValueError("vision source_head_dim must be even")
        if len(self.deepstack_visual_indexes) != 3 or list(self.deepstack_visual_indexes) != sorted(
            set(self.deepstack_visual_indexes)
        ):
            raise ValueError("vision encoder requires three strictly increasing deepstack indices")
        if any(not 0 <= index < self.depth for index in self.deepstack_visual_indexes):
            raise ValueError("deepstack index out of range")

    @property
    def source_head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def padded_head_dim(self) -> int:
        return ((self.source_head_dim + 63) // 64) * 64

    @property
    def patch_input_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size

    @property
    def merge_area(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def merged_dim(self) -> int:
        return self.hidden_size * self.merge_area


class H3VisionEntry(nn.Module):
    def __init__(self, config: VisionConfig, patches: int, bits: int) -> None:
        self.patches = patches
        if config.patch_input_dim % 64 == 0:
            self.patch_embed = nn.Linear(config.patch_input_dim, config.hidden_size, bias=True, bits=bits)
        else:
            self.patch_embed = nn.Linear(config.patch_input_dim, config.hidden_size, bias=True, precision=None)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self._configure_bindings(config)

    def _configure_bindings(self, config: VisionConfig) -> None:
        self.set_checkpoint_bindings(
            {
                "patch_embed.weight": CheckpointBinding(
                    "model.visual.patch_embed.proj.weight",
                    (TensorTransform("reshape", (config.hidden_size, config.patch_input_dim)),),
                    absolute=True,
                ),
                "patch_embed.bias": CheckpointBinding("model.visual.patch_embed.proj.bias", absolute=True),
                "pos_embed.weight": CheckpointBinding("model.visual.pos_embed.weight", absolute=True),
            }
        )


class H3VisionQKV(nn.Module):
    def __init__(self, config: VisionConfig, patches: int, bits: int) -> None:
        self.patches = patches
        self.heads = config.num_heads
        self.head_dim = config.padded_head_dim
        inner = self.heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, inner, bias=True, bits=bits)
        self.k_proj = nn.Linear(config.hidden_size, inner, bias=True, bits=bits)
        self.v_proj = nn.Linear(config.hidden_size, inner, bias=True, bits=bits)
        self.rope = RoPE()
        self._configure_bindings(config)

    def _configure_bindings(self, config: VisionConfig) -> None:
        source_head = config.source_head_dim
        half = source_head // 2
        pad_half = (self.head_dim - source_head) // 2
        inner = self.heads * self.head_dim
        source_inner = self.heads * source_head
        bindings: dict[str, CheckpointBinding] = {}
        for part, name in enumerate(("q_proj", "k_proj", "v_proj")):
            weight_transforms: list[TensorTransform] = [
                TensorTransform.narrow(axis=0, start=part * source_inner, length=source_inner),
            ]
            bias_transforms: list[TensorTransform] = [
                TensorTransform.narrow(axis=0, start=part * source_inner, length=source_inner),
            ]
            if pad_half > 0:
                weight_transforms.extend(
                    [
                        TensorTransform("reshape", (self.heads, 2, half, config.hidden_size)),
                        TensorTransform.pad(axis=2, before=0, after=pad_half),
                        TensorTransform("reshape", (inner, config.hidden_size)),
                    ]
                )
                bias_transforms.extend(
                    [
                        TensorTransform("reshape", (self.heads, 2, half)),
                        TensorTransform.pad(axis=2, before=0, after=pad_half),
                        TensorTransform("reshape", (inner,)),
                    ]
                )
            bindings[f"{name}.weight"] = CheckpointBinding("qkv.weight", tuple(weight_transforms))
            bindings[f"{name}.bias"] = CheckpointBinding("qkv.bias", tuple(bias_transforms))
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shape = (1, self.patches, self.heads, self.head_dim)
        query = reshape(self.q_proj(hidden), shape)
        key = reshape(self.k_proj(hidden), shape)
        value = transpose(reshape(self.v_proj(hidden), shape), (0, 2, 1, 3))
        query = transpose(self.rope(query, rope_cos, rope_sin), (0, 2, 1, 3))
        key = transpose(self.rope(key, rope_cos, rope_sin), (0, 2, 1, 3))
        return query, key, value


class H3VisionOutput(nn.Module):
    def __init__(self, config: VisionConfig, patches: int, bits: int) -> None:
        self.patches = patches
        self.inner = config.num_heads * config.padded_head_dim
        self.proj = nn.Linear(self.inner, config.hidden_size, bias=True, bits=bits)
        self._configure_bindings(config)

    def _configure_bindings(self, config: VisionConfig) -> None:
        half = config.source_head_dim // 2
        pad_half = (config.padded_head_dim - config.source_head_dim) // 2
        bindings: dict[str, CheckpointBinding] = {}
        if pad_half > 0:
            bindings["proj.weight"] = CheckpointBinding(
                "proj.weight",
                (
                    TensorTransform("reshape", (config.hidden_size, config.num_heads, 2, half)),
                    TensorTransform.pad(axis=3, before=0, after=pad_half),
                    TensorTransform("reshape", (config.hidden_size, self.inner)),
                ),
            )
        else:
            bindings["proj.weight"] = CheckpointBinding("proj.weight")
        bindings["proj.bias"] = CheckpointBinding("proj.bias")
        self.set_checkpoint_bindings(bindings)

    def forward(self, context: Tensor) -> Tensor:
        merged = reshape(transpose(context, (0, 2, 1, 3)), (self.patches, self.inner))
        return self.proj(merged)


class H3VisionMLP(nn.Module):
    def __init__(self, config: VisionConfig, bits: int) -> None:
        padded_inter = ((config.intermediate_size + 63) // 64) * 64
        pad_tail = padded_inter - config.intermediate_size
        self.linear_fc1 = nn.Linear(config.hidden_size, padded_inter, bias=True, bits=bits)
        self.linear_fc2 = nn.Linear(padded_inter, config.hidden_size, bias=True, bits=bits)
        if pad_tail > 0:
            self._configure_bindings(pad_tail)

    def _configure_bindings(self, pad_tail: int) -> None:
        # Zero-padding fc1 out + fc2 in preserves exact output since gelu(0) == 0.
        self.set_checkpoint_bindings(
            {
                "linear_fc1.weight": CheckpointBinding(
                    "linear_fc1.weight", (TensorTransform.pad(axis=0, before=0, after=pad_tail),)
                ),
                "linear_fc1.bias": CheckpointBinding(
                    "linear_fc1.bias", (TensorTransform.pad(axis=0, before=0, after=pad_tail),)
                ),
                "linear_fc2.weight": CheckpointBinding(
                    "linear_fc2.weight", (TensorTransform.pad(axis=1, before=0, after=pad_tail),)
                ),
                "linear_fc2.bias": CheckpointBinding("linear_fc2.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.linear_fc2(gelu(self.linear_fc1(hidden), approximate=True))


class H3VisionMerger(nn.Model):
    def __init__(
        self,
        config: VisionConfig,
        patches: int,
        bits: int,
        *,
        use_postshuffle_norm: bool,
    ) -> None:
        self.merged_tokens = patches // config.merge_area
        self.merged_dim = config.merged_dim
        self.use_postshuffle_norm = use_postshuffle_norm
        norm_dim = self.merged_dim if use_postshuffle_norm else config.hidden_size
        self.norm = nn.LayerNorm(norm_dim, eps=config.layer_norm_eps)
        self.linear_fc1 = nn.Linear(self.merged_dim, self.merged_dim, bias=True, bits=bits)
        self.linear_fc2 = nn.Linear(self.merged_dim, config.out_hidden_size, bias=True, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        if self.use_postshuffle_norm:
            merged = self.norm(reshape(hidden, (self.merged_tokens, self.merged_dim)))
        else:
            merged = reshape(self.norm(hidden), (self.merged_tokens, self.merged_dim))
        return self.linear_fc2(gelu(self.linear_fc1(merged), approximate=False))


class VisionEntry(H3VisionEntry, nn.Model):
    def forward(self, pixels: Tensor, indices: Tensor, weights: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(valid, (self.patches, 1))
        pixels = mul(pixels, keep)
        pos_embeds = self.pos_embed(reshape(indices, (self.patches, 4)))
        pos_weights = reshape(weights, (self.patches, 4, 1))
        positions = reduce_sum(mul(pos_embeds, pos_weights), dim=1)
        return mul(add(self.patch_embed(pixels), positions), keep)


class VisionProjection(nn.Model):
    def __init__(self, config: VisionConfig, window: int, bits: int, kv_precision: str) -> None:
        self.window = window
        self.kv_precision = kv_precision
        self.scale = config.source_head_dim**-0.5
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = H3VisionQKV(config, window, bits)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        cos_t = transpose(cosine, (0, 2, 1, 3))
        sin_t = transpose(sine, (0, 2, 1, 3))
        q, k, v = self.attn(self.norm1(hidden), cos_t, sin_t)
        k, v = pack_kv_if_hmfp8(k, v, kv_precision=self.kv_precision)
        return mul(q, self.scale), k, v


class VisionPostAttention(nn.Model):
    def __init__(self, config: VisionConfig, window: int, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.attn = H3VisionOutput(config, window, attention_bits)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = H3VisionMLP(config, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, valid: Tensor) -> Tensor:
        # Native dynamic attention leaves inactive Q rows unwritten, including within the last window.
        context = mul(context, reshape(valid, (1, 1, self.window, 1)))
        hidden = add(hidden, self.attn(context))
        return add(hidden, self.mlp(self.norm2(hidden)))


def compose_vision_encoder(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: VisionConfig,
    *,
    pixel_values: tir.TensorHandle,
    pos_indices: tir.TensorHandle,
    pos_weights: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    valid_patch_mask: tir.TensorHandle,
    active_patches: tir.TensorHandle,
    output_spec: tir.TensorSpec,
    patch_sequence_length: int,
    window: int,
    bits: int,
    attention_bits: int,
    ffn_bits: int,
    kv_precision: str,
) -> tuple[tir.TensorHandle, tir.TensorHandle, tir.TensorHandle, tir.TensorHandle]:
    """Register stages and wire the windowed dynamic vision encoder and DeepStack mergers."""
    capacity = patch_sequence_length
    width, heads, dim = config.hidden_size, config.num_heads, config.padded_head_dim

    state = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_hidden")
    residual = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_residual")
    entry = builder.stage(VisionEntry(config, window, bits))
    with graph.loop(1) as layer:
        with graph.loop(active_patches, capacity=capacity // window, tile=window) as index:
            graph.call(
                entry,
                graph.view(pixel_values, (window, config.patch_input_dim), axis=0, index=index),
                graph.view(pos_indices, (window * 4,), axis=0, index=index),
                graph.view(pos_weights, (window * 4,), axis=0, index=index),
                graph.view(valid_patch_mask, (window,), axis=0, index=index),
                outputs=(graph.view(state, (window, width), axis=0, index=index),),
                layer=layer,
            )

    qkv_shape = (1, heads, capacity, dim)
    q_spec, k_spec, v_spec = qkv_workspace_specs(qkv_shape, kv_precision=kv_precision)
    qkv = (
        graph.buffer(q_spec, name="vision_query", native=True),
        graph.buffer(k_spec, name="vision_key", native=True),
        graph.buffer(v_spec, name="vision_value", native=True),
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="vision_context")
    attention = builder.stage(
        StaticAttentionStage(
            tiles=(384, 1024) if kv_precision == "hmfp8" else (512, 1024),
            head_tile=4 if kv_precision == "hmfp8" and (heads, dim) == (16, 128) else None,
        ),
        native_io=True,
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        projection = builder.stage(
            VisionProjection(config, window, attention_bits, kv_precision),
            prefix="model.visual.blocks",
            indices=indices,
        )
        post = builder.stage(
            VisionPostAttention(config, window, attention_bits, ffn_bits),
            prefix="model.visual.blocks",
            indices=indices,
        )
        with graph.loop(active_patches, capacity=capacity // window, tile=window) as index:
            graph.call(
                projection,
                graph.view(source, (window, width), axis=0, index=index),
                graph.view(rope_cos, (1, 1, window, dim), axis=2, index=index),
                graph.view(rope_sin, (1, 1, window, dim), axis=2, index=index),
                outputs=tuple(graph.view(buf, (1, heads, window, dim), axis=2, index=index) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            attention_mask,
            active_patches,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_patches, capacity=capacity // window, tile=window) as index:
            graph.call(
                post,
                graph.view(source, (window, width), axis=0, index=index),
                graph.view(context, (1, heads, window, dim), axis=2, index=index),
                graph.view(valid_patch_mask, (window,), axis=0, index=index),
                outputs=(graph.view(target, (window, width), axis=0, index=index),),
                layer=layer,
            )

    def merge(hidden: Any, buffer_name: str, prefix: str, *, postshuffle: bool) -> tir.TensorHandle:
        stage = builder.stage(H3VisionMerger(config, window, bits, use_postshuffle_norm=postshuffle), prefix=prefix)
        result = graph.buffer(output_spec, name=buffer_name)
        with graph.loop(1) as layer:
            with graph.loop(active_patches, capacity=capacity // window, tile=window) as index:
                graph.call(
                    stage,
                    graph.view(hidden, (window, width), axis=0, index=index),
                    outputs=(
                        graph.view(result, (window // config.merge_area, config.out_hidden_size), axis=0, index=index),
                    ),
                    layer=layer,
                )
        return result

    taps: list[tir.TensorHandle] = []
    start = 0
    for tap, end in enumerate((*[i + 1 for i in config.deepstack_visual_indexes], config.depth)):
        if end > start:
            previous = state
            state = append_ping_pong_layers(graph, (start, end), state, residual, emit_layer)
            if state is residual:
                residual = previous
        if tap < 3:
            taps.append(merge(state, f"deepstack_{tap}", f"model.visual.deepstack_merger_list.{tap}", postshuffle=True))
        start = end
    image_embeds = merge(state, "image_embeds", "model.visual.merger", postshuffle=False)
    return image_embeds, taps[0], taps[1], taps[2]
