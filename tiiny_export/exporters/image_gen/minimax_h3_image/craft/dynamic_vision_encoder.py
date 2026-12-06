"""One image-capacity graph with windowed projections and globally bidirectional attention."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    Tensor,
    add,
    full,
    greater,
    mul,
    nn,
    reduce_sum,
    reshape,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.vision_encoder import (
    H3VisionEntry,
    H3VisionMerger,
    H3VisionMLP,
    H3VisionOutput,
    H3VisionQKV,
    VisionConfig,
)


class VisionEntry(H3VisionEntry):
    def forward(self, pixels: Tensor, indices: Tensor, weights: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.patches, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        pixels = where(keep, pixels, zero)
        positions = reduce_sum(
            mul(self.pos_embed(reshape(indices, (self.patches, 4))), reshape(weights, (self.patches, 4, 1))), dim=1
        )
        return where(keep, add(self.patch_embed(pixels), positions), zero)


class VisionProjection(nn.Model):
    def __init__(self, config: VisionConfig, window: int, bits: int, kv_precision: str) -> None:
        self.window = window
        self.kv_precision = kv_precision
        self.scale = config.source_head_dim**-0.5
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = H3VisionQKV(config, window, bits)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        keep = reshape(greater(valid, 0.0), (self.window, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        hidden = where(keep, hidden, zero)
        q, k, v = self.attn(self.norm1(hidden), transpose(cosine, (0, 2, 1, 3)), transpose(sine, (0, 2, 1, 3)))
        keep = reshape(keep, (1, 1, self.window, 1))
        zero = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep, k, zero), where(keep, v, zero), kv_precision=self.kv_precision)
        return where(keep, mul(q, self.scale), zero), k, v


class VisionPostAttention(nn.Model):
    def __init__(self, config: VisionConfig, window: int, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.attn = H3VisionOutput(config, window, attention_bits)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = H3VisionMLP(config, ffn_bits)

    def forward(self, hidden: Tensor, context: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.window, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        hidden = where(keep, hidden, zero)
        # Native dynamic attention leaves inactive Q rows unwritten, including within the last window.
        context = where(reshape(keep, (1, 1, self.window, 1)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        hidden = add(hidden, self.attn(context))
        return where(keep, add(hidden, self.mlp(self.norm2(hidden))), zero)


def build_dynamic_vision_encoder(
    config: VisionConfig,
    *,
    patch_sequence_length: int = 6144,
    window: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    kv_precision: str = "float16",
    name: str | None = None,
) -> ComponentGraph:
    capacity = patch_sequence_length
    if type(window) is not int or window <= 0 or window % (64 * config.merge_area):
        raise ValueError("vision window must contain a multiple of 64 complete merge groups")
    if type(capacity) is not int or capacity <= 0 or capacity % window:
        raise ValueError("vision capacity must be a positive multiple of the window")
    attention_bits = bits if attention_bits is None else attention_bits
    ffn_bits = bits if ffn_bits is None else ffn_bits
    width, heads, dim = config.hidden_size, config.num_heads, config.padded_head_dim
    inputs = {
        "pixel_values": tir.TensorSpec((capacity, config.patch_input_dim)),
        "pos_indices": tir.TensorSpec((capacity * 4,), "int32"),
        "pos_weights": tir.TensorSpec((capacity * 4,)),
        "rope_cos": tir.TensorSpec((1, 1, capacity, dim)),
        "rope_sin": tir.TensorSpec((1, 1, capacity, dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, capacity)),
        "valid_patch_mask": tir.TensorSpec((capacity,)),
        "active_patches": tir.TensorSpec((1,), "int32"),
    }
    outputs = {
        name: tir.TensorSpec((capacity // config.merge_area, config.out_hidden_size))
        for name in ("image_embeds", "deepstack_0", "deepstack_1", "deepstack_2")
    }
    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs, input_layouts={"rope_cos": "4W32C", "rope_sin": "4W32C"})
    active = graph.input("active_patches")
    state = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_hidden")
    residual = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_residual")
    entry = bindings.stage(VisionEntry(config, window, bits))
    with graph.loop(1) as layer:
        with graph.loop(active, capacity=capacity // window, tile=window) as index:
            graph.call(
                entry,
                graph.view(graph.input("pixel_values"), (window, config.patch_input_dim), axis=0, index=index),
                graph.view(graph.input("pos_indices"), (window * 4,), axis=0, index=index),
                graph.view(graph.input("pos_weights"), (window * 4,), axis=0, index=index),
                graph.view(graph.input("valid_patch_mask"), (window,), axis=0, index=index),
                outputs=(graph.view(state, (window, width), axis=0, index=index),),
                layer=layer,
            )
    qkv_shape = (1, heads, capacity, dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision=kv_precision),
            ("vision_query", "vision_key", "vision_value"),
            strict=True,
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="vision_context")
    attention = replace(
        bindings.stage(
            StaticAttentionStage(
                tiles=(384, 1024) if kv_precision == "hmfp8" else (512, 1024),
                head_tile=4 if kv_precision == "hmfp8" and (heads, dim) == (16, 128) else None,
            )
        ),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        projection = bindings.stage(
            VisionProjection(config, window, attention_bits, kv_precision),
            prefix="model.visual.blocks",
            indices=indices,
        )
        post = bindings.stage(
            VisionPostAttention(config, window, attention_bits, ffn_bits), prefix="model.visual.blocks", indices=indices
        )
        with graph.loop(active, capacity=capacity // window, tile=window) as index:
            graph.call(
                projection,
                graph.view(source, (window, width), axis=0, index=index),
                graph.view(graph.input("rope_cos"), (1, 1, window, dim), axis=2, index=index),
                graph.view(graph.input("rope_sin"), (1, 1, window, dim), axis=2, index=index),
                graph.view(graph.input("valid_patch_mask"), (window,), axis=0, index=index),
                outputs=tuple(graph.view(buf, (1, heads, window, dim), axis=2, index=index) for buf in qkv),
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
        with graph.loop(active, capacity=capacity // window, tile=window) as index:
            graph.call(
                post,
                graph.view(source, (window, width), axis=0, index=index),
                graph.view(context, (1, heads, window, dim), axis=2, index=index),
                graph.view(graph.input("valid_patch_mask"), (window,), axis=0, index=index),
                outputs=(graph.view(target, (window, width), axis=0, index=index),),
                layer=layer,
            )

    def merge(hidden: Any, output: str, prefix: str, *, postshuffle: bool) -> Any:
        stage = bindings.stage(H3VisionMerger(config, window, bits, use_postshuffle_norm=postshuffle), prefix=prefix)
        result = graph.buffer(outputs[output], name=output)
        with graph.loop(1) as layer:
            with graph.loop(active, capacity=capacity // window, tile=window) as index:
                graph.call(
                    stage,
                    graph.view(hidden, (window, width), axis=0, index=index),
                    outputs=(
                        graph.view(result, (window // config.merge_area, config.out_hidden_size), axis=0, index=index),
                    ),
                    layer=layer,
                )
        return result

    results = {}
    start = 0
    for tap, end in enumerate((*[i + 1 for i in config.deepstack_visual_indexes], config.depth)):
        if end > start:
            previous = state
            state = append_ping_pong_layers(graph, (start, end), state, residual, emit_layer)
            if state is residual:
                residual = previous
        if tap < 3:
            output = f"deepstack_{tap}"
            results[output] = merge(state, output, f"model.visual.deepstack_merger_list.{tap}", postshuffle=True)
        start = end
    results["image_embeds"] = merge(state, "image_embeds", "model.visual.merger", postshuffle=False)
    return bindings.finish(
        name or f"minimax_h3_image_dynamic_vision_p{capacity}",
        "vision_encoder",
        graph.build({key: results[key] for key in outputs}),
        inputs,
        outputs,
    )
