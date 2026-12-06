"""Layer-major chunked causal prefill and windowed bidirectional token refiner."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    FlashAttention,
    Tensor,
    add,
    arange,
    full,
    greater,
    less,
    mul,
    nn,
    reshape,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.graph import FP16_MASK_FLOOR, ComponentGraph, GraphBuilder
from tiiny_export.exporters.common.craft.schedule import (
    CopyHidden,
    append_ping_pong_layers,
    chunked_prefill_cursors,
    copy_windowed_prefix,
)
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.text_encoder import (
    H3ContextEmbedder,
    H3RefinerFeedForward,
    H3RefinerFinalNorm,
    H3RefinerQKV,
    H3TextAttention,
    H3TextMLP,
    H3TextQKV,
    TextConfig,
)


class ChunkedTextAttention(H3TextAttention):
    def __init__(self, config: TextConfig, window: int, bits: int) -> None:
        super().__init__(config, window, bits)
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        self.attention = FlashAttention(config.num_attention_heads, num_kv_heads=config.num_key_value_heads)

    def forward(
        self,
        hidden: Tensor,
        cosine: Tensor,
        sine: Tensor,
        mask: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        past: Tensor,
        current: Tensor,
    ) -> Tensor:
        q, k, v = H3TextQKV.forward(self, hidden, transpose(cosine, (0, 2, 1, 3)), transpose(sine, (0, 2, 1, 3)))
        k = self.cache(k, key_cache, valid_length=past, current_length=current)
        v = self.cache(v, value_cache, valid_length=past, current_length=current)
        context = self.attention(q, k, v, past_seq_length=past, current_input_length=current)
        # Mask undefined attention tail before output-projection activation packing.
        context = where(
            reshape(mask, (1, 1, self.length, 1)),
            context,
            full((1, 1, 1, 1), 0.0, dtype="float16"),
        )
        return self.o_proj(reshape(transpose(context, (0, 2, 1, 3)), (1, self.length, self.heads * self.width)))


class ChunkedTextLayer(nn.Model):
    def __init__(self, config: TextConfig, window: int, attention_bits: int, ffn_bits: int) -> None:
        self.window = window
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = ChunkedTextAttention(config, window, attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = H3TextMLP(config, ffn_bits)

    def forward(
        self,
        hidden: Tensor,
        cosine: Tensor,
        sine: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        past: Tensor,
        current: Tensor,
    ) -> Tensor:
        keep = reshape(less(arange(self.window, dtype="int32"), current), (1, self.window, 1))
        one = full((1, 1, 1), 1.0, dtype="float16")
        hidden = where(keep, hidden, one)
        hidden = add(
            hidden,
            self.self_attn(self.input_layernorm(hidden), cosine, sine, keep, key_cache, value_cache, past, current),
        )
        hidden = add(hidden, self.mlp(self.post_attention_layernorm(hidden)))
        return where(keep, hidden, one)


class ChunkedTextDeepstack(ChunkedTextLayer):
    def forward(
        self,
        hidden: Tensor,
        cosine: Tensor,
        sine: Tensor,
        key_cache: Tensor,
        value_cache: Tensor,
        past: Tensor,
        current: Tensor,
        deepstack: Tensor,
    ) -> Tensor:
        hidden = super().forward(hidden, cosine, sine, key_cache, value_cache, past, current)
        keep = reshape(less(arange(self.window, dtype="int32"), current), (1, self.window, 1))
        deepstack = where(keep, deepstack, full((1, 1, 1), 0.0, dtype="float16"))
        return add(hidden, deepstack)


class RefinerProjection(nn.Model):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.scale = config.refiner_head_dim**-0.5
        self.norm1 = nn.RMSNorm(config.dit_hidden_size, eps=config.refiner_eps)
        self.attn = H3RefinerQKV(config, 1024, bits)

    def forward(self, hidden: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        keep = reshape(greater(mask, FP16_MASK_FLOOR), (1, 1024, 1))
        hidden = where(keep, hidden, full((1, 1, 1), 1.0, dtype="float16"))
        q, k, v = self.attn(self.norm1(hidden))
        keep = transpose(greater(mask, FP16_MASK_FLOOR), (0, 1, 3, 2))
        zero = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep, k, zero), where(keep, v, zero), kv_precision="hmfp8")
        return mul(q, self.scale), k, v


class RefinerOutput(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.to_out = nn.Linear(
            config.refiner_heads * config.refiner_head_dim, config.dit_hidden_size, bias=False, bits=bits
        )
        self.set_checkpoint_bindings({"to_out.weight": CheckpointBinding("to_out.0.weight")})

    def forward(self, hidden: Tensor) -> Tensor:
        return self.to_out(hidden)


class RefinerPostAttention(nn.Model):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.inner = config.refiner_heads * config.refiner_head_dim
        self.attn = RefinerOutput(config, bits)
        self.norm2 = nn.RMSNorm(config.dit_hidden_size, eps=config.refiner_eps)
        self.ff = H3RefinerFeedForward(config, bits)

    def forward(self, hidden: Tensor, context: Tensor, mask: Tensor) -> Tensor:
        keep = greater(mask, FP16_MASK_FLOOR)
        context = where(transpose(keep, (0, 1, 3, 2)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        keep = reshape(keep, (1, 512, 1))
        one = full((1, 1, 1), 1.0, dtype="float16")
        hidden = where(keep, hidden, one)
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, 512, self.inner))
        hidden = add(hidden, self.attn(merged))
        hidden = add(hidden, self.ff(self.norm2(hidden)))
        return where(keep, hidden, one)


def build_dynamic_text_encoder(
    config: TextConfig,
    *,
    sequence_length: int,
    window: int = 512,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    refiner_bits: int = 8,
    cache_hmfp8: bool = True,
    layer_range: tuple[int, int] | None = None,
    component: str = "text_encoder",
    name: str | None = None,
) -> ComponentGraph:
    """Keep all token outputs; callers retain two writable temporary KV buffers.

    Only the active prefix of the output is defined. Cache contents need not be
    cleared between layers or requests: every layer restarts with past=0.
    Packed K uses D, V uses S. Window starts are 64-aligned and only the last
    window is partial, so no persistent FP16 V tail is needed.
    """
    capacity = sequence_length
    if window not in (512, 1024) or type(capacity) is not int or capacity <= 0 or capacity % 1024:
        raise ValueError("text capacity must be a positive multiple of 1024; window must be 512 or 1024")
    start, end = (0, config.num_export_layers) if layer_range is None else layer_range
    if not 0 <= start < end <= config.num_export_layers or (start == 0 and end < 3) or 0 < start < 3:
        raise ValueError("text chunks must contain complete DeepStack injection and valid layer ranges")
    if refiner_bits not in (4, 8):
        raise ValueError("refiner_bits must be 4 or 8")
    if type(cache_hmfp8) is not bool:
        raise ValueError("cache_hmfp8 must be a bool")
    attention_bits = bits if attention_bits is None else attention_bits
    ffn_bits = bits if ffn_bits is None else ffn_bits
    width, dim = config.hidden_size, config.head_dim
    shape = (1, capacity, width)
    cache_shape = (1, config.num_key_value_heads, capacity, dim)
    inputs = {
        "inputs_embeds": tir.TensorSpec(shape),
        "rope_cos": tir.TensorSpec((1, 1, capacity, dim)),
        "rope_sin": tir.TensorSpec((1, 1, capacity, dim)),
        "active_tokens": tir.TensorSpec((1,), "int32"),
        "key_cache": (
            tir.TensorSpec(cache_shape, "int8", packing=tir.Hmfp8Packing(axis=3))
            if cache_hmfp8
            else tir.TensorSpec(cache_shape)
        ),
        "value_cache": (
            tir.TensorSpec(cache_shape, "int8", packing=tir.Hmfp8Packing(axis=2))
            if cache_hmfp8
            else tir.TensorSpec(cache_shape)
        ),
    }
    if start == 0:
        inputs.update({f"deepstack_{i}": tir.TensorSpec(shape) for i in range(3)})
    final = end == config.num_export_layers
    if final:
        inputs["conditioning_mask"] = tir.TensorSpec((1, 1, 1, capacity))
    out_name = "text_features" if final else "hidden_states_out"
    outputs = {out_name: tir.TensorSpec((1, capacity, config.dit_hidden_size if final else width))}
    bindings = GraphBuilder(bits)
    layouts = {"rope_cos": "4W32C", "rope_sin": "4W32C"}
    if start == 0:
        layouts.update({f"deepstack_{i}": "4W32C" for i in range(3)})
    graph = tir.GraphBuilder(inputs, input_layouts=layouts)
    active = graph.input("active_tokens")
    state = graph.buffer(tir.TensorSpec(shape), name="text_hidden_workspace")
    residual = graph.buffer(tir.TensorSpec(shape), name="text_residual_workspace")
    copy = bindings.stage(CopyHidden())
    copy_windowed_prefix(
        graph,
        copy,
        graph.input("inputs_embeds"),
        state,
        active,
        capacity=capacity,
        window_size=window,
        window_shape=(1, window, width),
    )
    reset, count, advance = chunked_prefill_cursors(window)

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        deepstack = graph.input(f"deepstack_{indices[0]}") if len(indices) == 1 and indices[0] < 3 else None
        model = (ChunkedTextDeepstack if deepstack is not None else ChunkedTextLayer)(
            config, window, attention_bits, ffn_bits
        )
        stage = replace(
            bindings.stage(model, prefix="model.language_model.layers", indices=indices), codegen_backend="cpp-v2"
        )
        offset = graph.call(reset, active)
        with graph.loop(active, capacity=capacity // window, tile=window) as index:
            current = graph.call(count, active, offset)
            args = (
                graph.view(source, (1, window, width), axis=1, index=index),
                graph.view(graph.input("rope_cos"), (1, 1, window, dim), axis=2, index=index),
                graph.view(graph.input("rope_sin"), (1, 1, window, dim), axis=2, index=index),
                graph.input("key_cache"),
                graph.input("value_cache"),
                offset,
                current,
            )
            if deepstack is not None:
                args += (graph.view(deepstack, (1, window, width), axis=1, index=index),)
            graph.call(
                stage, *args, outputs=(graph.view(target, (1, window, width), axis=1, index=index),), layer=layer
            )
            graph.call(advance, offset, outputs=(offset,))

    if start == 0:
        for index in range(3):
            with graph.loop(1) as layer:
                emit_layer(state, residual, (index,), layer)
            state, residual = residual, state
    hidden = append_ping_pong_layers(graph, (max(3, start), end), state, residual, emit_layer)
    if final:
        hidden = _append_refiner(graph, bindings, config, hidden, active, capacity, refiner_bits)
    return bindings.finish(
        name or f"minimax_h3_image_{component}_chunked_t{capacity}_w{window}",
        component,
        graph.build({out_name: hidden}),
        inputs,
        outputs,
    )


def _append_refiner(
    graph: tir.GraphBuilder,
    bindings: GraphBuilder,
    config: TextConfig,
    hidden: Any,
    active: Any,
    cap: int,
    refiner_bits: int,
) -> Any:
    projection = bindings.stage(H3ContextEmbedder(config, refiner_bits))
    width, heads, dim = config.dit_hidden_size, config.refiner_heads, config.refiner_head_dim
    state = graph.buffer(tir.TensorSpec((1, cap, width)), name="refiner_hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, cap, width)), name="refiner_residual_workspace")
    with graph.loop(1) as layer:
        with graph.loop(active, capacity=cap // 512, tile=512) as window:
            graph.call(
                projection,
                graph.view(hidden, (1, 512, config.hidden_size), axis=1, index=window),
                outputs=(graph.view(state, (1, 512, width), axis=1, index=window),),
                layer=layer,
            )
    shape = (1, heads, cap, dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(shape, kv_precision="hmfp8"),
            ("refiner_query", "refiner_key", "refiner_value"),
            strict=True,
        )
    )
    context = graph.buffer(tir.TensorSpec(shape), name="refiner_context")
    attention = replace(
        bindings.stage(StaticAttentionStage(tiles=(384, 1024), head_tile=4 if (heads, dim) == (56, 128) else None)),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_refiner(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        projection = bindings.stage(
            RefinerProjection(config, refiner_bits), prefix="token_refiner.refiner_blocks", indices=indices
        )
        post = bindings.stage(
            RefinerPostAttention(config, refiner_bits), prefix="token_refiner.refiner_blocks", indices=indices
        )
        with graph.loop(active, capacity=cap // 1024, tile=1024) as window:
            graph.call(
                projection,
                graph.view(source, (1, 1024, width), axis=1, index=window),
                graph.view(graph.input("conditioning_mask"), (1, 1, 1, 1024), axis=3, index=window),
                outputs=tuple(graph.view(buf, (1, heads, 1024, dim), axis=2, index=window) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            graph.input("conditioning_mask"),
            active,
            outputs=(graph.view(context, shape),),
            layer=layer,
        )
        with graph.loop(active, capacity=cap // 512, tile=512) as window:
            graph.call(
                post,
                graph.view(source, (1, 512, width), axis=1, index=window),
                graph.view(context, (1, heads, 512, dim), axis=2, index=window),
                graph.view(graph.input("conditioning_mask"), (1, 1, 1, 512), axis=3, index=window),
                outputs=(graph.view(target, (1, 512, width), axis=1, index=window),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, config.num_refiner_layers), state, residual, emit_refiner)
    final_norm = bindings.stage(H3RefinerFinalNorm(config))
    result = graph.buffer(tir.TensorSpec((1, cap, width)), name="text_features_workspace")
    with graph.loop(1) as layer:
        with graph.loop(active, capacity=cap // 512, tile=512) as window:
            graph.call(
                final_norm,
                graph.view(hidden, (1, 512, width), axis=1, index=window),
                outputs=(graph.view(result, (1, 512, width), axis=1, index=window),),
                layer=layer,
            )
    return result
