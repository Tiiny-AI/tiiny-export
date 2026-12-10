"""Native dense attention and windowed PostAttention/FFN for the image DiT ABI."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    Tensor,
    add,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    sub,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import (
    StaticAttentionStage,
    pack_kv_if_hmfp8,
    qkv_workspace_specs,
)
from tiiny_export.exporters.common.craft.graph import GraphBuilder, KeepToAttentionMask
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers

from .dit import (
    DiTConfig,
    H3DenoiserEntry,
    H3DenoiserExit,
    H3DenoiserFeedForward,
    H3DenoiserOutputProjection,
    H3DenoiserQKV,
    _select_modulation,
)


class ImageExit(H3DenoiserExit):
    def forward(self, hidden: Tensor, temb: Tensor, selector: Tensor) -> Tensor:
        selector = reshape(transpose(selector, (1, 2, 0)), (self.length, 6))
        return super().forward(hidden, temb, selector)


class ImageModulation(nn.Model):
    def __init__(self, config: DiTConfig, bits: int) -> None:
        self.width = config.hidden_size
        self.adaln_proj = nn.Linear(config.time_embed_dim, 18 * self.width, bias=True, bits=bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "adaln_proj.weight": CheckpointBinding("adaln_proj.linear.weight"),
                "adaln_proj.bias": CheckpointBinding("adaln_proj.linear.bias"),
            }
        )

    def forward(self, temb: Tensor) -> Tensor:
        return reshape(self.adaln_proj(silu(temb)), (6, 6, self.width))


class ImageQKV(nn.Model):
    def __init__(self, config: DiTConfig, length: int, bits: int) -> None:
        self.length = length
        self.width = config.hidden_size
        self.scale = config.attention_head_dim**-0.5
        self.norm1 = nn.RMSNorm(self.width, eps=config.norm_eps / config.residual_scale**2)
        self.attn = H3DenoiserQKV(config, length, bits)

    def forward(
        self,
        hidden: Tensor,
        modulation: Tensor,
        selector: Tensor,
        cosine: Tensor,
        sine: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        cols = tuple(reshape(slice_tensor(selector, 0, row, row + 1), (1, self.length, 1)) for row in range(6))
        shift = _select_modulation(cols, modulation, 0, self.width)
        scale = _select_modulation(cols, modulation, 1, self.width)
        normalized = add(mul(self.norm1(hidden), add(scale, 1.0)), shift)
        query, key, value = self.attn(normalized, cosine, sine)
        key, value = pack_kv_if_hmfp8(key, value, kv_precision="hmfp8")
        return mul(query, self.scale), key, value


class ImagePostAttention(nn.Model):
    def __init__(self, config: DiTConfig, length: int, attention_bits: int, ffn_bits: int) -> None:
        self.length = length
        self.width = config.hidden_size
        self.inner = config.num_attention_heads * config.attention_head_dim
        self.attn = H3DenoiserOutputProjection(config, attention_bits)
        self.norm2 = nn.RMSNorm(self.width, eps=config.norm_eps / config.residual_scale**2)
        self.ff = H3DenoiserFeedForward(config, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, modulation: Tensor, selector: Tensor) -> Tensor:
        cols = tuple(reshape(slice_tensor(selector, 0, row, row + 1), (1, self.length, 1)) for row in range(6))
        gate1 = _select_modulation(cols, modulation, 2, self.width)
        # Read a BHSD window with its parent's head stride; transpose before o_proj in this block.
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.length, self.inner))
        residual = add(hidden, mul(self.attn(merged), gate1))
        shift2 = _select_modulation(cols, modulation, 3, self.width)
        scale2 = _select_modulation(cols, modulation, 4, self.width)
        gate2 = _select_modulation(cols, modulation, 5, self.width)
        normalized = add(mul(self.norm2(residual), add(scale2, 1.0)), shift2)
        return add(residual, mul(self.ff(normalized), gate2))


class DynamicEntry(H3DenoiserEntry, nn.Model):
    def __init__(self, config: DiTConfig, capacity: int, bits: int) -> None:
        super().__init__(config, bits)
        self.capacity = capacity
        self.freq_dim = config.freq_dim

    def forward(self, features: Tensor, selector: Tensor) -> tuple[Tensor, Tensor]:
        temb = self.linear_2(silu(self.linear_1(reshape(features, (2, self.freq_dim)))))
        return transpose(reshape(selector, (self.capacity // 64, 64, 6)), (2, 0, 1)), temb


class DynamicContinuationEntry(nn.Model):
    def __init__(self, capacity: int, embedding_dim: int) -> None:
        self.capacity = capacity
        self.embedding_dim = embedding_dim

    def forward(self, embedding: Tensor, selector: Tensor) -> tuple[Tensor, Tensor]:
        return (
            transpose(reshape(selector, (self.capacity // 64, 64, 6)), (2, 0, 1)),
            reshape(embedding, (2, self.embedding_dim)),
        )


class ScaleHidden(nn.Model):
    def __init__(self, scale: float) -> None:
        self.scale = scale

    def forward(self, hidden: Tensor, keep: Tensor) -> Tensor:
        keep_seq = reshape(keep, (1, 1024, 1))
        # Keep padding rows at 1.0 so scaled RMSNorm (eps = 1e-5 / 1024^2) never sees a zero row.
        return add(mul(mul(hidden, self.scale), keep_seq), sub(1.0, keep_seq))


class DynamicQKV(ImageQKV):
    def forward(
        self, hidden: Tensor, modulation: Tensor, selector: Tensor, cosine: Tensor, sine: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        cos_t = transpose(cosine, (0, 2, 1, 3))
        sin_t = transpose(sine, (0, 2, 1, 3))
        return super().forward(hidden, modulation, selector, cos_t, sin_t)


class DynamicPostAttention(ImagePostAttention):
    def forward(self, hidden: Tensor, context: Tensor, modulation: Tensor, selector: Tensor, keep: Tensor) -> Tensor:
        # Attention does not write skipped Q rows. Clear them before activation quantization.
        context = mul(context, transpose(keep, (0, 1, 3, 2)))
        return super().forward(hidden, context, modulation, selector)


def compose_denoiser(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: DiTConfig,
    *,
    hidden_states: tir.TensorHandle,
    timestep_state: tir.TensorHandle,
    adaln_selector: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    packed_length: int,
    start: int,
    end: int,
    bits: int,
    attention_bits: int,
    ffn_bits: int,
    sensitive_bits: int,
) -> tuple[tir.TensorHandle, tir.TensorHandle | None]:
    """Register stages and wire the windowed dynamic DiT chunk schedule."""
    first, final = start == 0, end == config.num_layers
    width, heads, dim = config.hidden_size, config.num_attention_heads, config.attention_head_dim
    hidden_shape = (1, packed_length, width)
    qkv_shape = (1, heads, packed_length, dim)

    state = graph.buffer(tir.TensorSpec(hidden_shape), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec(hidden_shape), name="residual_workspace")
    selector_shape = (6, packed_length // 64, 64)
    selectors = graph.buffer(tir.TensorSpec(selector_shape), name="selector_workspace")

    if first:
        entry = builder.stage(DynamicEntry(config, packed_length, sensitive_bits))
        _, temb = graph.call(
            entry,
            graph.view(timestep_state, (1, 2, config.freq_dim)),
            adaln_selector,
            outputs=(graph.view(selectors, selector_shape, axis=1), "temb"),
            output_layout="128C",
        )
    else:
        entry = builder.stage(DynamicContinuationEntry(packed_length, config.time_embed_dim))
        _, temb = graph.call(
            entry,
            graph.view(timestep_state, (1, 2, config.time_embed_dim)),
            adaln_selector,
            outputs=(graph.view(selectors, selector_shape, axis=1), "temb"),
            output_layout="128C",
        )

    # Later packages receive the already scaled residual stream.
    scale = builder.stage(ScaleHidden(1 / config.residual_scale if first else 1.0))
    with graph.loop(active_tokens, capacity=packed_length // 1024, tile=1024) as window:
        graph.call(
            scale,
            graph.view(hidden_states, (1, 1024, width), axis=1, index=window),
            graph.view(attention_mask, (1, 1, 1, 1024), axis=3, index=window),
            outputs=(graph.view(state, (1, 1024, width), axis=1, index=window),),
        )

    q_spec, k_spec, v_spec = qkv_workspace_specs(qkv_shape, kv_precision="hmfp8")
    qkv = (
        graph.buffer(q_spec, name="query_workspace", native=True),
        graph.buffer(k_spec, name="key_workspace", native=True),
        graph.buffer(v_spec, name="value_workspace", native=True),
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="attention_workspace")
    mask_buf = graph.buffer(tir.TensorSpec((1, 1, 1, packed_length)), name="full_mask_workspace")
    graph.call(
        builder.stage(KeepToAttentionMask()),
        attention_mask,
        outputs=(graph.view(mask_buf, (1, 1, 1, packed_length), axis=3, offset=0),),
    )
    attention = builder.stage(
        StaticAttentionStage(tiles=(384, 1024), head_tile=4 if (heads, dim) == (56, 128) else None),
        native_io=True,
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        modulation = builder.stage(ImageModulation(config, bits), prefix="transformer_blocks", indices=indices)
        qkv_stage = builder.stage(
            DynamicQKV(config, 1024, attention_bits), prefix="transformer_blocks", indices=indices
        )
        post = builder.stage(
            DynamicPostAttention(config, 512, attention_bits, ffn_bits), prefix="transformer_blocks", indices=indices
        )
        values = graph.call(modulation, temb, outputs=1, layer=layer)
        with graph.loop(active_tokens, capacity=packed_length // 1024, tile=1024) as window:
            graph.call(
                qkv_stage,
                graph.view(source, (1, 1024, width), axis=1, index=window),
                values,
                graph.view(selectors, (6, 16, 64), axis=1, index=window),
                graph.view(rope_cos, (1, 1, 1024, dim), axis=2, index=window),
                graph.view(rope_sin, (1, 1, 1024, dim), axis=2, index=window),
                outputs=tuple(graph.view(buf, (1, heads, 1024, dim), axis=2, index=window) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            mask_buf,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=packed_length // 512, tile=512) as window:
            graph.call(
                post,
                graph.view(source, (1, 512, width), axis=1, index=window),
                graph.view(context, (1, heads, 512, dim), axis=2, index=window),
                values,
                graph.view(selectors, (6, 8, 64), axis=1, index=window),
                graph.view(attention_mask, (1, 1, 1, 512), axis=3, index=window),
                outputs=(graph.view(target, (1, 512, width), axis=1, index=window),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (start, end), state, residual, emit_layer)
    if not final:
        return hidden, (temb if first else None)

    velocities = graph.buffer(
        tir.TensorSpec((1, packed_length, config.num_pdd_heads, config.patch_dim)),
        name="velocities_workspace",
    )
    exit_stage = builder.stage(ImageExit(config, 512, sensitive_bits))
    with graph.loop(1) as head:
        with graph.loop(active_tokens, capacity=packed_length // 512, tile=512) as window:
            graph.call(
                exit_stage,
                graph.view(hidden, (1, 512, width), axis=1, index=window),
                temb,
                graph.view(selectors, (6, 8, 64), axis=1, index=window),
                outputs=(
                    graph.view(
                        velocities,
                        (1, 512, config.num_pdd_heads, config.patch_dim),
                        axis=1,
                        index=window,
                    ),
                ),
                layer=head,
            )
    return velocities, None
