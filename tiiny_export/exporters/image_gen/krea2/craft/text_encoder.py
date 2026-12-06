"""Qwen3-VL text backbone for Krea 2, tapping 12 intermediate layers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir
import torch

from tiiny_craft import (
    HMFP,
    DerivedConstant,
    RoPE,
    Tensor,
    add,
    group_matmul,
    masked_softmax,
    mul,
    nn,
    reshape,
    silu,
    stack,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int = 2560
    intermediate_size: int = 9728
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    num_hidden_layers: int = 36
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0

    @classmethod
    def from_dict(cls, config: dict) -> TextConfig:
        text_cfg = config.get("text_config", config)
        if text_cfg.get("hidden_act", "silu") != "silu" or text_cfg.get("attention_bias", False):
            raise ValueError("Krea 2 text encoder requires Qwen3-VL SiLU/bias-free configuration")
        rope_params = text_cfg.get("rope_parameters") or {}
        rope_theta = float(rope_params.get("rope_theta", text_cfg.get("rope_theta", cls.rope_theta)))
        values = {name: text_cfg[name] for name in cls.__dataclass_fields__ if name in text_cfg}
        values["rope_theta"] = rope_theta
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
            )
            <= 0
        ):
            raise ValueError("text encoder dimensions and layer counts must be positive")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 64:
            raise ValueError("require integral GQA and head_dim divisible by 64")


@dataclass(frozen=True)
class TextRopeTable:
    length: int
    width: int
    theta: float
    sine: bool

    def build(self) -> np.ndarray:
        inverse = 1.0 / (self.theta ** (torch.arange(0, self.width, 2, dtype=torch.float32, device="cpu") / self.width))
        angles = torch.outer(torch.arange(self.length, dtype=torch.float32, device="cpu"), inverse)
        angles = torch.cat((angles, angles), dim=-1)
        return (angles.sin() if self.sine else angles.cos()).half().numpy().reshape(1, self.length, 1, self.width)


class TextAttention(nn.Module):
    def __init__(self, config: TextConfig, length: int, bits: int) -> None:
        self.length = length
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.width = config.head_dim
        self.cosine = DerivedConstant(
            f"text.rope.cos.{length}",
            (1, length, 1, self.width),
            "float16",
            TextRopeTable(length, self.width, config.rope_theta, False),
        )
        self.sine = DerivedConstant(
            f"text.rope.sin.{length}",
            (1, length, 1, self.width),
            "float16",
            TextRopeTable(length, self.width, config.rope_theta, True),
        )
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.width, bits=bits, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.width, bits=bits, bias=False)
        self.o_proj = nn.Linear(self.heads * self.width, config.hidden_size, bits=bits, bias=False)
        self.q_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)

    def forward(self, hidden: Tensor) -> Tensor:
        query = self.q_norm(reshape(self.q_proj(hidden), (1, self.length, self.heads, self.width)))
        key = self.k_norm(reshape(self.k_proj(hidden), (1, self.length, self.kv_heads, self.width)))
        value = transpose(reshape(self.v_proj(hidden), (1, self.length, self.kv_heads, self.width)), (0, 2, 1, 3))
        cosine = self.cosine.value()
        sine = self.sine.value()
        query = mul(transpose(RoPE()(query, cosine, sine), (0, 2, 1, 3)), self.width**-0.5)
        key = transpose(RoPE()(key, cosine, sine), (0, 2, 3, 1))
        scores = group_matmul(query, key, self.heads // self.kv_heads, precision=HMFP(8, 8))
        probabilities = masked_softmax(scores, 0)
        attended = group_matmul(probabilities, value, self.heads // self.kv_heads, precision=HMFP(8, 8))
        return self.o_proj(reshape(transpose(attended, (0, 2, 1, 3)), (1, self.length, self.heads * self.width)))


class TextMLP(nn.Module):
    def __init__(self, config: TextConfig, bits: int) -> None:
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=False)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.down_proj(mul(silu(self.gate_proj(hidden)), self.up_proj(hidden)))


class TextLayer(nn.Model):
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
        self.self_attn = TextAttention(config, length, bits if attention_bits is None else attention_bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = TextMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.input_layernorm(hidden)))
        return add(hidden, self.mlp(self.post_attention_layernorm(hidden)))


def _make_stack_block(count: int):
    params = ", ".join(f"h{i}: Tensor" for i in range(count))
    tuple_expr = ", ".join(f"h{i}" for i in range(count))
    source = f"def stack_taps({params}) -> Tensor:\n    return stack(({tuple_expr}), dim=2)\n"
    ns = {"Tensor": Tensor, "stack": stack}
    exec(compile(source, "<krea2.stack_taps>", "exec"), ns)
    return tir.block(ns["stack_taps"])


def build_text_encoder(
    config: TextConfig,
    *,
    context_length: int = 512,
    select_layers: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35),
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if context_length < 64 or context_length % 64:
        raise ValueError("context length must be a positive multiple of 64")
    layers = tuple(int(v) for v in select_layers)
    if not layers or tuple(sorted(set(layers))) != layers:
        raise ValueError("select_layers must be strictly increasing 1-based layer indices")
    if layers[0] < 1 or layers[-1] > config.num_hidden_layers:
        raise ValueError("select_layers exceed text encoder num_hidden_layers")

    builder = GraphBuilder(bits)
    hidden_spec = tir.TensorSpec((1, context_length, config.hidden_size))
    out_spec = tir.TensorSpec((1, context_length, len(layers), config.hidden_size))

    def _make_layer() -> TextLayer:
        return TextLayer(config, context_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits)

    graph = tir.GraphBuilder({"input_embeds": hidden_spec})
    (current,) = graph.inputs
    taps = []
    start = 0
    for stop in layers:
        first = builder.stage(_make_layer(), "language_model.layers", indices=(start,))
        current = graph.call(first, current, outputs=1)
        remaining = stop - start - 1
        if remaining > 0:
            body = builder.stage(_make_layer(), "language_model.layers", indices=range(start + 1, stop))
            with graph.loop(remaining):
                current = graph.call(body, current, outputs=(current,))
        taps.append(current)
        start = stop

    stack_stage = tir.stage(_make_stack_block(len(layers)))
    stacked = graph.call(stack_stage, *taps, outputs=1)
    program = graph.build({"text_features": stacked})

    return builder.finish(
        f"text_encoder_{context_length}",
        "text_encoder",
        program,
        {"input_embeds": hidden_spec},
        {"text_features": out_spec},
    )
