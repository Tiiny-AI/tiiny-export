"""Image DiT with runtime prefix lengths and fixed-size projection/FFN kernels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import tiiny_ir as tir

from tiiny_craft import Tensor, full, greater, mul, nn, reshape, silu, transpose, where
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, qkv_workspace_specs
from tiiny_export.exporters.common.craft.graph import FP16_MASK_FLOOR, ComponentGraph, GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.denoiser import (
    ImageExit,
    ImageModulation,
    ImagePostAttention,
    ImageQKV,
)
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.dit import DiTConfig, H3DenoiserEntry


class DynamicEntry(H3DenoiserEntry):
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

    def forward(self, hidden: Tensor, mask: Tensor) -> Tensor:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, 1024, 1))
        # A finite nonzero padding row also makes the tiny scaled RMSNorm epsilon safe.
        return where(keep, mul(hidden, self.scale), full((1, 1, 1), 1.0, dtype="float16"))


class DynamicQKV(ImageQKV):
    def forward(
        self, hidden: Tensor, modulation: Tensor, selector: Tensor, cosine: Tensor, sine: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, self.length, 1))
        hidden = where(keep, hidden, full((1, 1, 1), 1.0, dtype="float16"))
        return super().forward(
            hidden, modulation, selector, transpose(cosine, (0, 2, 1, 3)), transpose(sine, (0, 2, 1, 3)), mask
        )


class DynamicPostAttention(ImagePostAttention):
    def forward(self, hidden: Tensor, context: Tensor, modulation: Tensor, selector: Tensor, mask: Tensor) -> Tensor:
        keep = greater(mask, FP16_MASK_FLOOR)
        # Attention does not write skipped Q rows. Clear them before activation quantization.
        context = where(transpose(keep, (0, 1, 3, 2)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        keep = reshape(keep, (1, self.length, 1))
        one = full((1, 1, 1), 1.0, dtype="float16")
        result = super().forward(where(keep, hidden, one), context, modulation, selector)
        return where(keep, result, one)


def build_dynamic_denoiser(
    config: DiTConfig,
    *,
    packed_length: int,
    bits: int = 4,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    sensitive_bits: int = 8,
    name: str | None = None,
    layer_range: tuple[int, int] | None = None,
    component: str = "denoiser",
) -> ComponentGraph:
    if packed_length <= 0 or packed_length % 1024:
        raise ValueError("dynamic capacity must be a positive multiple of 1024")
    if sensitive_bits not in (4, 8):
        raise ValueError("sensitive_bits must be 4 or 8")
    start, end = (0, config.num_layers) if layer_range is None else layer_range
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= config.num_layers:
        raise ValueError("layer_range must be a nonempty interval within the DiT trunk")
    first, final = start == 0, end == config.num_layers
    attention_bits = bits if attention_bits is None else attention_bits
    ffn_bits = bits if ffn_bits is None else ffn_bits
    width, heads, dim = config.hidden_size, config.num_attention_heads, config.attention_head_dim
    hidden_shape, qkv_shape = (1, packed_length, width), (1, heads, packed_length, dim)
    inputs = {
        "hidden_states": tir.TensorSpec(hidden_shape),
        **(
            {"timestep_features": tir.TensorSpec((2, config.freq_dim))}
            if first
            else {"timestep_embedding": tir.TensorSpec((2, config.time_embed_dim))}
        ),
        "adaln_selector": tir.TensorSpec((packed_length, 6)),
        "rope_cos": tir.TensorSpec((1, 1, packed_length, dim)),
        "rope_sin": tir.TensorSpec((1, 1, packed_length, dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, packed_length)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
    }
    outputs = (
        {"image_velocities": tir.TensorSpec((1, packed_length, config.num_pdd_heads, config.patch_dim))}
        if final
        else {"hidden_states_out": tir.TensorSpec(hidden_shape)}
    )
    if first and not final:
        outputs["timestep_embedding"] = tir.TensorSpec((2, config.time_embed_dim))
    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    active = graph.input("active_tokens")
    state = graph.buffer(tir.TensorSpec(hidden_shape), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec(hidden_shape), name="residual_workspace")
    selector_shape = (6, packed_length // 64, 64)
    selectors = graph.buffer(tir.TensorSpec(selector_shape), name="selector_workspace")
    if first:
        entry = bindings.stage(DynamicEntry(config, packed_length, sensitive_bits))
        _, temb = graph.call(
            entry,
            graph.view(graph.input("timestep_features"), (1, 2, config.freq_dim)),
            graph.input("adaln_selector"),
            outputs=(graph.view(selectors, selector_shape, axis=1), "temb"),
            output_layout="128C",
        )
    else:
        entry = bindings.stage(DynamicContinuationEntry(packed_length, config.time_embed_dim))
        _, temb = graph.call(
            entry,
            graph.view(graph.input("timestep_embedding"), (1, 2, config.time_embed_dim)),
            graph.input("adaln_selector"),
            outputs=(graph.view(selectors, selector_shape, axis=1), "temb"),
            output_layout="128C",
        )
    # Later packages receive the already scaled residual stream.
    scale = bindings.stage(ScaleHidden(1 / config.residual_scale if first else 1.0))
    with graph.loop(active, capacity=packed_length // 1024, tile=1024) as window:
        graph.call(
            scale,
            graph.view(graph.input("hidden_states"), (1, 1024, width), axis=1, index=window),
            graph.view(graph.input("attention_mask"), (1, 1, 1, 1024), axis=3, index=window),
            outputs=(graph.view(state, (1, 1024, width), axis=1, index=window),),
        )
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision="hmfp8"),
            ("query_workspace", "key_workspace", "value_workspace"),
            strict=True,
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="attention_workspace")
    attention = replace(
        bindings.stage(StaticAttentionStage(tiles=(384, 1024), head_tile=4 if (heads, dim) == (56, 128) else None)),
        codegen_backend="cpp-v2",
        native_io=True,
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        modulation = bindings.stage(ImageModulation(config, bits), prefix="transformer_blocks", indices=indices)
        qkv_stage = bindings.stage(
            DynamicQKV(config, 1024, attention_bits), prefix="transformer_blocks", indices=indices
        )
        post = bindings.stage(
            DynamicPostAttention(config, 512, attention_bits, ffn_bits), prefix="transformer_blocks", indices=indices
        )
        values = graph.call(modulation, temb, outputs=1, layer=layer)
        with graph.loop(active, capacity=packed_length // 1024, tile=1024) as window:
            graph.call(
                qkv_stage,
                graph.view(source, (1, 1024, width), axis=1, index=window),
                values,
                graph.view(selectors, (6, 16, 64), axis=1, index=window),
                graph.view(graph.input("rope_cos"), (1, 1, 1024, dim), axis=2, index=window),
                graph.view(graph.input("rope_sin"), (1, 1, 1024, dim), axis=2, index=window),
                graph.view(graph.input("attention_mask"), (1, 1, 1, 1024), axis=3, index=window),
                outputs=tuple(graph.view(buf, (1, heads, 1024, dim), axis=2, index=window) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            graph.input("attention_mask"),
            active,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active, capacity=packed_length // 512, tile=512) as window:
            graph.call(
                post,
                graph.view(source, (1, 512, width), axis=1, index=window),
                graph.view(context, (1, heads, 512, dim), axis=2, index=window),
                values,
                graph.view(selectors, (6, 8, 64), axis=1, index=window),
                graph.view(graph.input("attention_mask"), (1, 1, 1, 512), axis=3, index=window),
                outputs=(graph.view(target, (1, 512, width), axis=1, index=window),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (start, end), state, residual, emit_layer)
    if not final:
        results = {"hidden_states_out": hidden}
        if first:
            results["timestep_embedding"] = temb
        return bindings.finish(
            name or f"minimax_h3_image_{component}_dynamic_tok{packed_length}",
            component,
            graph.build(results),
            inputs,
            outputs,
        )
    velocities = graph.buffer(outputs["image_velocities"], name="velocities_workspace")
    exit_stage = bindings.stage(ImageExit(config, 512, sensitive_bits))
    with graph.loop(1) as head:
        with graph.loop(active, capacity=packed_length // 512, tile=512) as window:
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
    return bindings.finish(
        name or f"minimax_h3_image_{component}_dynamic_tok{packed_length}",
        component,
        graph.build({"image_velocities": velocities}),
        inputs,
        outputs,
    )
