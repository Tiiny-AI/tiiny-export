"""FLUX 3 Qwen3-VL text encoder with 8-layer hidden taps and scaled DiT projection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    FlashAttention,
    MaskedAdd,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    arange,
    full,
    group_matmul,
    less,
    mul,
    nn,
    reshape,
    silu,
    softmax,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.graph import GraphBuilder
from tiiny_export.exporters.common.craft.schedule import (
    CopyHidden,
    append_ping_pong_layers,
    chunked_prefill_cursors,
    copy_windowed_prefix,
)
from tiiny_export.exporters.image_gen.flux3_klein.specs import TEXT_LAYERS


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_hidden_layers: int = 36
    rms_norm_eps: float = 1e-6
    vocab_size: int = 151936
    projected_dim: int = 3072
    output_layers: tuple[int, ...] = TEXT_LAYERS

    @classmethod
    def from_dict(cls, data: dict) -> TextConfig:
        text_cfg = data.get("text_config", data)
        if text_cfg.get("hidden_act", "silu") != "silu" or text_cfg.get("attention_bias", False):
            raise ValueError("FLUX 3 text encoder requires SiLU and bias-free Qwen3-VL text attention")
        values = {name: text_cfg[name] for name in cls.__dataclass_fields__ if name in text_cfg}
        if "output_layers" in values:
            values["output_layers"] = tuple(int(layer) for layer in values["output_layers"])
        return cls(**values)

    def __post_init__(self) -> None:
        if (
            min(
                self.hidden_size,
                self.intermediate_size,
                self.num_hidden_layers,
                self.head_dim,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.projected_dim,
            )
            <= 0
        ):
            raise ValueError("FLUX 3 text encoder dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 64:
            raise ValueError("FLUX 3 text encoder requires integral GQA and 64-aligned head_dim")
        if not self.output_layers or list(self.output_layers) != sorted(set(self.output_layers)):
            raise ValueError("output_layers must be strictly increasing")
        if self.output_layers[0] < 1 or self.output_layers[-1] > self.num_hidden_layers:
            raise ValueError("output_layers must lie within 1..num_hidden_layers")


class Flux3TextAttention(nn.Module):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.width = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.width, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.width, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)
        self.rope = RoPE()
        self.masked_add = MaskedAdd()

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, attention_mask: Tensor) -> Tensor:
        q_normed = self.q_norm(reshape(self.q_proj(hidden), (1, self.length, self.heads, self.width)))
        k_normed = self.k_norm(reshape(self.k_proj(hidden), (1, self.length, self.kv_heads, self.width)))
        value = transpose(reshape(self.v_proj(hidden), (1, self.length, self.kv_heads, self.width)), (0, 2, 1, 3))
        query = mul(transpose(self.rope(q_normed, cosine, sine), (0, 2, 1, 3)), self.width**-0.5)
        key = transpose(self.rope(k_normed, cosine, sine), (0, 2, 3, 1))
        scores = group_matmul(query, key, self.heads // self.kv_heads, precision=HMFP(8, 8))
        probabilities = softmax(self.masked_add(scores, attention_mask), dim=-1)
        attended = group_matmul(probabilities, value, self.heads // self.kv_heads, precision=HMFP(8, 8))
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, self.length, self.heads * self.width)))


class Flux3TextMLP(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class Flux3TextLayer(nn.Model):
    def __init__(
        self,
        config: TextConfig,
        length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Flux3TextAttention(config, length, bits if attention_bits is None else attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Flux3TextMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, attention_mask: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden), cosine, sine, attention_mask))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


class _Flux3TextTapBase(nn.Model):
    def __init__(
        self,
        hidden_size: int,
        projected_dim: int,
        *,
        tap_index: int,
        residual_scale: float,
        bits: int,
    ) -> None:
        proj_name = f"txt_tap_{tap_index}"
        self._proj = nn.Linear(hidden_size, projected_dim, bits=bits, bias=False)
        setattr(self, proj_name, self._proj)
        self._configure_bindings(proj_name, hidden_size, tap_index, residual_scale)

    def _configure_bindings(
        self, proj_name: str, hidden_size: int, tap_index: int, residual_scale: float
    ) -> None:
        self.set_checkpoint_bindings(
            {
                f"{proj_name}.weight": CheckpointBinding(
                    "txt_in.weight",
                    (
                        TensorTransform.narrow(axis=1, start=tap_index * hidden_size, length=hidden_size),
                        TensorTransform.scale(1.0 / residual_scale),
                    ),
                )
            }
        )


class Flux3TextTapFirst(_Flux3TextTapBase):
    def forward(self, hidden: Tensor) -> Tensor:
        return self._proj(hidden)


class Flux3TextTapAccumulate(_Flux3TextTapBase):
    def forward(self, hidden: Tensor, accumulator: Tensor) -> Tensor:
        return add(accumulator, self._proj(hidden))


class ChunkedAttention(Flux3TextAttention):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        super().__init__(config, length, bits)
        self.cache = nn.KVCache(axis=2, need_align=True, write_back=True)
        # Padding queries are retained but padding keys stay masked. Pure causal
        # attention cannot represent this policy; masked static GQA uses FP16 KV.
        self.flash = FlashAttention(self.heads, num_kv_heads=self.kv_heads, is_causal=False)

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
        q = self.q_norm(reshape(self.q_proj(hidden), (1, self.length, self.heads, self.width)))
        k = self.k_norm(reshape(self.k_proj(hidden), (1, self.length, self.kv_heads, self.width)))
        cos_t = transpose(cosine, (0, 2, 1, 3))
        sin_t = transpose(sine, (0, 2, 1, 3))
        q = transpose(self.rope(q, cos_t, sin_t), (0, 2, 1, 3))
        k = transpose(self.rope(k, cos_t, sin_t), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(hidden), (1, self.length, self.kv_heads, self.width)), (0, 2, 1, 3))
        k = self.cache(k, key_cache, valid_length=past, current_length=current)
        v = self.cache(v, value_cache, valid_length=past, current_length=current)
        context = self.flash(q, k, v, past_seq_length=past, current_input_length=current, mask=mask)
        keep = reshape(less(arange(self.length, dtype="int32"), current), (1, 1, self.length, 1))
        context = where(keep, context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.length, self.heads * self.width))
        return self.o_proj(merged)


class ChunkedLayer(Flux3TextLayer):
    def __init__(
        self,
        config: TextConfig,
        length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        super().__init__(config, length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits)
        self.self_attn = ChunkedAttention(config, length, bits if attention_bits is None else attention_bits)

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
        keep = reshape(less(arange(self.self_attn.length, dtype="int32"), current), (1, self.self_attn.length, 1))
        one = full((1, 1, 1), 1.0, dtype="float16")
        hidden = where(keep, hidden, one)
        attended = self.self_attn(
            self.input_layernorm(hidden), cosine, sine, mask, key_cache, value_cache, past, current
        )
        hidden = add(hidden, attended)
        result = add(hidden, self.mlp(self.post_attention_layernorm(hidden)))
        return where(keep, result, one)


def compose_text_encoder(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TextConfig,
    *,
    input_embeds: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    key_cache: tir.TensorHandle,
    value_cache: tir.TensorHandle,
    sequence_length: int,
    residual_scale: float,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
) -> tir.TensorHandle:
    """Wire chunked masked text prefill and eight residual-scaled layer taps."""
    window = gcd(sequence_length, 512)
    width = config.hidden_size
    dim = config.head_dim
    hidden_spec = tir.TensorSpec((1, sequence_length, width))
    projected_spec = tir.TensorSpec((1, sequence_length, config.projected_dim))
    state = graph.buffer(hidden_spec, name="text_state")
    residual = graph.buffer(hidden_spec, name="text_residual")
    projected = graph.buffer(projected_spec, name="projected_text")
    projected_other = graph.buffer(projected_spec, name="projected_text_other")

    copy_windowed_prefix(
        graph,
        builder.stage(CopyHidden()),
        input_embeds,
        state,
        active_tokens,
        capacity=sequence_length,
        window_size=window,
        window_shape=(1, window, width),
    )
    reset, count, advance = chunked_prefill_cursors(window)

    def emit(source: tir.TensorHandle, target: tir.TensorHandle, indices: Sequence[int], layer: Any) -> None:
        model = ChunkedLayer(config, window, bits, attention_bits=attention_bits, ffn_bits=ffn_bits)
        stage = builder.stage(model, prefix="model.language_model.layers", indices=indices, codegen_backend="cpp-v2")
        offset = graph.call(reset, active_tokens)
        with graph.loop(active_tokens, capacity=sequence_length // window, tile=window) as index:
            current = graph.call(count, active_tokens, offset)
            graph.call(
                stage,
                graph.view(source, (1, window, width), axis=1, index=index),
                graph.view(rope_cos, (1, 1, window, dim), axis=2, index=index),
                graph.view(rope_sin, (1, 1, window, dim), axis=2, index=index),
                graph.view(attention_mask, (1, 1, window, sequence_length), axis=2, index=index),
                key_cache,
                value_cache,
                offset,
                current,
                outputs=(graph.view(target, (1, window, width), axis=1, index=index),),
                layer=layer,
            )
            graph.call(advance, offset, outputs=(offset,))

    start = 0
    for tap, stop in enumerate(config.output_layers):
        hidden = append_ping_pong_layers(graph, (start, stop), state, residual, emit)
        tap_cls = Flux3TextTapFirst if tap == 0 else Flux3TextTapAccumulate
        stage = builder.stage(
            tap_cls(width, config.projected_dim, tap_index=tap, residual_scale=residual_scale, bits=bits)
        )
        destination = projected_other if tap else projected
        with graph.loop(1) as layer:
            with graph.loop(active_tokens, capacity=sequence_length // window, tile=window) as index:
                hidden_view = graph.view(hidden, (1, window, width), axis=1, index=index)
                target_view = graph.view(destination, (1, window, config.projected_dim), axis=1, index=index)
                if tap:
                    prev_view = graph.view(projected, (1, window, config.projected_dim), axis=1, index=index)
                    graph.call(stage, hidden_view, prev_view, outputs=(target_view,), layer=layer)
                else:
                    graph.call(stage, hidden_view, outputs=(target_view,), layer=layer)
        if tap:
            projected, projected_other = projected_other, projected
        if hidden is residual:
            state, residual = residual, state
        start = stop
    return projected
