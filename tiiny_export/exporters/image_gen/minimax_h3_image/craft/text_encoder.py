"""MiniMax H3 Image merged text conditioner: 50L Qwen3-VL + deepstack + context_embedder + 2L refiner."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    FlashAttention,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    arange,
    full,
    less,
    mul,
    nn,
    reshape,
    silu,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.attention import StaticAttentionStage, pack_kv_if_hmfp8, qkv_workspace_specs
from tiiny_export.exporters.common.craft.graph import GraphBuilder, KeepToAttentionMask
from tiiny_export.exporters.common.craft.schedule import (
    CopyHidden,
    append_ping_pong_layers,
    chunked_prefill_cursors,
    copy_windowed_prefix,
)


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 5120
    intermediate_size: int = 25600
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_export_layers: int = 50
    rms_norm_eps: float = 1e-6
    vocab_size: int = 151936
    # Conditioning (context_embedder + 2-layer TokenRefiner) from transformer/config.json:
    dit_hidden_size: int = 5376
    refiner_heads: int = 56
    refiner_head_dim: int = 128
    refiner_ffn_dim: int = 14336
    num_refiner_layers: int = 2
    refiner_eps: float = 1e-5

    @classmethod
    def from_dicts(cls, text_data: dict, transformer_data: dict | None = None) -> TextConfig:
        text_cfg = text_data.get("text_config", text_data)
        if text_cfg.get("hidden_act", "silu") != "silu" or text_cfg.get("attention_bias", False):
            raise ValueError("MiniMax H3 Image text encoder requires SiLU and bias-free Qwen3-VL attention")
        values: dict = {}
        for field in (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rms_norm_eps",
            "vocab_size",
        ):
            if field in text_cfg:
                values[field] = text_cfg[field]
        if "num_export_layers" in text_cfg:
            values["num_export_layers"] = int(text_cfg["num_export_layers"])
        elif "num_hidden_layers" in text_cfg and int(text_cfg["num_hidden_layers"]) < 50:
            values["num_export_layers"] = int(text_cfg["num_hidden_layers"])
        if transformer_data:
            if "hidden_size" in transformer_data:
                values["dit_hidden_size"] = int(transformer_data["hidden_size"])
            if "num_attention_heads" in transformer_data:
                values["refiner_heads"] = int(transformer_data["num_attention_heads"])
            if "attention_head_dim" in transformer_data:
                values["refiner_head_dim"] = int(transformer_data["attention_head_dim"])
            if "ffn_dim" in transformer_data:
                values["refiner_ffn_dim"] = int(transformer_data["ffn_dim"])
            if "num_refiner_layers" in transformer_data:
                values["num_refiner_layers"] = int(transformer_data["num_refiner_layers"])
            if "qk_norm_eps" in transformer_data:
                values["refiner_eps"] = float(transformer_data["qk_norm_eps"])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.head_dim,
                self.num_export_layers,
                self.dit_hidden_size,
                self.refiner_heads,
                self.refiner_head_dim,
                self.refiner_ffn_dim,
                self.num_refiner_layers,
            )
            <= 0
        ):
            raise ValueError("MiniMax H3 Image text encoder dimensions and layer counts must be positive")
        if self.num_export_layers < 3:
            raise ValueError("MiniMax H3 Image text encoder requires at least 3 layers for deepstack injection")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 64:
            raise ValueError("MiniMax H3 Image text encoder requires integral GQA and 64-aligned head_dim")
        if self.refiner_head_dim % 64:
            raise ValueError("MiniMax H3 Image token refiner requires 64-aligned head_dim")


class H3TextQKV(nn.Module):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.width = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.width, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)
        self.rope = RoPE()

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q_normed = self.q_norm(reshape(self.q_proj(hidden), (1, self.length, self.heads, self.width)))
        k_normed = self.k_norm(reshape(self.k_proj(hidden), (1, self.length, self.kv_heads, self.width)))
        query = transpose(self.rope(q_normed, cosine, sine), (0, 2, 1, 3))
        key = transpose(self.rope(k_normed, cosine, sine), (0, 2, 1, 3))
        value = transpose(reshape(self.v_proj(hidden), (1, self.length, self.kv_heads, self.width)), (0, 2, 1, 3))
        return query, key, value


class H3TextMLP(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        gated = silu(self.gate_proj(hidden))
        return self.down_proj(mul(gated, self.up_proj(hidden)))


class H3ContextEmbedder(nn.Model):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.context_embedder = nn.Linear(config.hidden_size, config.dit_hidden_size, bias=True, bits=bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "context_embedder.weight": CheckpointBinding("context_embedder.weight", absolute=True),
                "context_embedder.bias": CheckpointBinding("context_embedder.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.context_embedder(hidden)


class H3RefinerQKV(nn.Module):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.refiner_heads
        self.width = config.refiner_head_dim
        inner = self.heads * self.width
        self.to_q = nn.Linear(config.dit_hidden_size, inner, bias=False, bits=bits)
        self.to_k = nn.Linear(config.dit_hidden_size, inner, bias=False, bits=bits)
        self.to_v = nn.Linear(config.dit_hidden_size, inner, bias=False, bits=bits)
        self.norm_q = nn.RMSNorm(self.width, eps=config.refiner_eps)
        self.norm_k = nn.RMSNorm(self.width, eps=config.refiner_eps)

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        shape = (1, self.length, self.heads, self.width)
        q_normed = self.norm_q(reshape(self.to_q(hidden), shape))
        k_normed = self.norm_k(reshape(self.to_k(hidden), shape))
        query = transpose(q_normed, (0, 2, 1, 3))
        key = transpose(k_normed, (0, 2, 1, 3))
        value = transpose(reshape(self.to_v(hidden), shape), (0, 2, 1, 3))
        return query, key, value


class H3RefinerFeedForward(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.up = nn.Linear(config.dit_hidden_size, config.refiner_ffn_dim, bias=False, bits=bits)
        self.gate = nn.Linear(config.dit_hidden_size, config.refiner_ffn_dim, bias=False, bits=bits)
        self.down = nn.Linear(config.refiner_ffn_dim, config.dit_hidden_size, bias=False, bits=bits)
        self._configure_bindings(config.refiner_ffn_dim)

    def _configure_bindings(self, ffn_dim: int) -> None:
        self.set_checkpoint_bindings(
            {
                "up.weight": CheckpointBinding(
                    "net.0.proj.weight",
                    (TensorTransform.narrow(axis=0, start=0, length=ffn_dim),),
                ),
                "gate.weight": CheckpointBinding(
                    "net.0.proj.weight",
                    (TensorTransform.narrow(axis=0, start=ffn_dim, length=ffn_dim),),
                ),
                "down.weight": CheckpointBinding("net.2.weight"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down(mul(self.up(hidden), silu(self.gate(hidden))))


class H3RefinerFinalNorm(nn.Model):
    def __init__(self, config: TextConfig) -> None:
        self.final_norm = nn.RMSNorm(config.dit_hidden_size, eps=config.refiner_eps)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {"final_norm.weight": CheckpointBinding("token_refiner.final_norm.weight", absolute=True)}
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.final_norm(hidden)


class ChunkedTextAttention(H3TextQKV):
    def __init__(self, config: TextConfig, window: int, bits: int) -> None:
        super().__init__(config, window, bits)
        self.o_proj = nn.Linear(self.heads * self.width, config.hidden_size, bits=bits, bias=False)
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
        cos_t = transpose(cosine, (0, 2, 1, 3))
        sin_t = transpose(sine, (0, 2, 1, 3))
        q, k, v = super().forward(hidden, cos_t, sin_t)
        k = self.cache(k, key_cache, valid_length=past, current_length=current)
        v = self.cache(v, value_cache, valid_length=past, current_length=current)
        context = self.attention(q, k, v, past_seq_length=past, current_input_length=current)
        # Mask undefined attention tail before output-projection activation packing.
        context = where(
            reshape(mask, (1, 1, self.length, 1)),
            context,
            full((1, 1, 1, 1), 0.0, dtype="float16"),
        )
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.length, self.heads * self.width))
        return self.o_proj(merged)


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
        normed = self.input_layernorm(hidden)
        attended = self.self_attn(normed, cosine, sine, keep, key_cache, value_cache, past, current)
        hidden = add(hidden, attended)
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

    def forward(self, hidden: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, v = self.attn(self.norm1(hidden))
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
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

    def forward(self, hidden: Tensor, context: Tensor, keep: Tensor) -> Tensor:
        context = mul(context, transpose(keep, (0, 1, 3, 2)))
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, 512, self.inner))
        hidden = add(hidden, self.attn(merged))
        return add(hidden, self.ff(self.norm2(hidden)))


def _append_refiner(
    graph: tir.GraphBuilder,
    builder: GraphBuilder,
    config: TextConfig,
    hidden: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    conditioning_mask: tir.TensorHandle,
    capacity: int,
    refiner_bits: int,
) -> tir.TensorHandle:
    projection = builder.stage(H3ContextEmbedder(config, refiner_bits))
    width, heads, dim = config.dit_hidden_size, config.refiner_heads, config.refiner_head_dim
    state = graph.buffer(tir.TensorSpec((1, capacity, width)), name="refiner_hidden_workspace")
    residual = graph.buffer(tir.TensorSpec((1, capacity, width)), name="refiner_residual_workspace")
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=capacity // 512, tile=512) as window:
            graph.call(
                projection,
                graph.view(hidden, (1, 512, config.hidden_size), axis=1, index=window),
                outputs=(graph.view(state, (1, 512, width), axis=1, index=window),),
                layer=layer,
            )

    shape = (1, heads, capacity, dim)
    q_spec, k_spec, v_spec = qkv_workspace_specs(shape, kv_precision="hmfp8")
    qkv = (
        graph.buffer(q_spec, name="refiner_query", native=True),
        graph.buffer(k_spec, name="refiner_key", native=True),
        graph.buffer(v_spec, name="refiner_value", native=True),
    )
    context = graph.buffer(tir.TensorSpec(shape), name="refiner_context")
    mask_buf = graph.buffer(tir.TensorSpec((1, 1, 1, capacity)), name="refiner_mask_workspace")
    graph.call(
        builder.stage(KeepToAttentionMask()),
        conditioning_mask,
        outputs=(graph.view(mask_buf, (1, 1, 1, capacity), axis=3, offset=0),),
    )
    attention = builder.stage(
        StaticAttentionStage(tiles=(384, 1024), head_tile=4 if (heads, dim) == (56, 128) else None),
        native_io=True,
    )

    def emit_refiner(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        proj_stage = builder.stage(
            RefinerProjection(config, refiner_bits), prefix="token_refiner.refiner_blocks", indices=indices
        )
        post = builder.stage(
            RefinerPostAttention(config, refiner_bits), prefix="token_refiner.refiner_blocks", indices=indices
        )
        with graph.loop(active_tokens, capacity=capacity // 1024, tile=1024) as window:
            graph.call(
                proj_stage,
                graph.view(source, (1, 1024, width), axis=1, index=window),
                outputs=tuple(graph.view(buf, (1, heads, 1024, dim), axis=2, index=window) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            mask_buf,
            active_tokens,
            outputs=(graph.view(context, shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=capacity // 512, tile=512) as window:
            graph.call(
                post,
                graph.view(source, (1, 512, width), axis=1, index=window),
                graph.view(context, (1, heads, 512, dim), axis=2, index=window),
                graph.view(conditioning_mask, (1, 1, 1, 512), axis=3, index=window),
                outputs=(graph.view(target, (1, 512, width), axis=1, index=window),),
                layer=layer,
            )

    hidden = append_ping_pong_layers(graph, (0, config.num_refiner_layers), state, residual, emit_refiner)
    final_norm = builder.stage(H3RefinerFinalNorm(config))
    result = graph.buffer(tir.TensorSpec((1, capacity, width)), name="text_features_workspace")
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=capacity // 512, tile=512) as window:
            graph.call(
                final_norm,
                graph.view(hidden, (1, 512, width), axis=1, index=window),
                outputs=(graph.view(result, (1, 512, width), axis=1, index=window),),
                layer=layer,
            )
    return result


def compose_text_encoder(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TextConfig,
    *,
    inputs_embeds: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    key_cache: tir.TensorHandle,
    value_cache: tir.TensorHandle,
    deepstack_inputs: tuple[tir.TensorHandle, ...],
    conditioning_mask: tir.TensorHandle | None,
    capacity: int,
    window: int,
    start: int,
    end: int,
    attention_bits: int,
    ffn_bits: int,
    refiner_bits: int,
) -> tir.TensorHandle:
    """Register stages and wire the chunked causal Qwen3-VL prefix and optional token refiner."""
    width, dim = config.hidden_size, config.head_dim
    shape = (1, capacity, width)
    state = graph.buffer(tir.TensorSpec(shape), name="text_hidden_workspace")
    residual = graph.buffer(tir.TensorSpec(shape), name="text_residual_workspace")
    copy = builder.stage(CopyHidden())
    copy_windowed_prefix(
        graph,
        copy,
        inputs_embeds,
        state,
        active_tokens,
        capacity=capacity,
        window_size=window,
        window_shape=(1, window, width),
    )
    reset, count, advance = chunked_prefill_cursors(window)

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        deepstack = deepstack_inputs[indices[0]] if len(indices) == 1 and indices[0] < 3 else None
        model = (ChunkedTextDeepstack if deepstack is not None else ChunkedTextLayer)(
            config, window, attention_bits, ffn_bits
        )
        stage = builder.stage(model, prefix="model.language_model.layers", indices=indices, codegen_backend="cpp-v2")
        offset = graph.call(reset, active_tokens)
        with graph.loop(active_tokens, capacity=capacity // window, tile=window) as index:
            current = graph.call(count, active_tokens, offset)
            args: tuple[Any, ...] = (
                graph.view(source, (1, window, width), axis=1, index=index),
                graph.view(rope_cos, (1, 1, window, dim), axis=2, index=index),
                graph.view(rope_sin, (1, 1, window, dim), axis=2, index=index),
                key_cache,
                value_cache,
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
    if conditioning_mask is not None:
        hidden = _append_refiner(
            graph, builder, config, hidden, active_tokens, conditioning_mask, capacity, refiner_bits
        )
    return hidden
