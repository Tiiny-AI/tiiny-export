"""SD3.5 CLIP-L and CLIP-G text encoder Craft graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    DerivedConstant,
    Tensor,
    TensorTransform,
    add,
    gelu,
    matmul,
    mul,
    nn,
    reduce_sum,
    reshape,
    sigmoid,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft.graph import FP16_MASK_FLOOR, ComponentGraph, GraphBuilder


@dataclass(frozen=True)
class CLIPConfig:
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_attention_heads: int = 12
    num_hidden_layers: int = 12
    projection_dim: int = 768
    max_position_embeddings: int = 77
    vocab_size: int = 49408
    layer_norm_eps: float = 1e-5
    hidden_act: str = "quick_gelu"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_dict(cls, config: dict) -> CLIPConfig:
        values = {name: config[name] for name in cls.__dataclass_fields__ if name in config}
        return cls(**values)

    def __post_init__(self) -> None:
        if min(self.hidden_size, self.intermediate_size, self.num_attention_heads, self.num_hidden_layers) <= 0:
            raise ValueError("CLIP dimensions and layer counts must be positive")
        if self.hidden_size % self.num_attention_heads or self.head_dim % 64:
            raise ValueError("CLIP requires 64-aligned head_dim")
        if self.num_hidden_layers < 2:
            raise ValueError("SD3.5 CLIP requires at least 2 layers for penultimate hidden state")
        if self.hidden_act not in ("quick_gelu", "gelu", "gelu_new"):
            raise ValueError(f"unsupported CLIP hidden_act: {self.hidden_act!r}")


@dataclass(frozen=True)
class CausalMaskConstant:
    sequence_length: int

    def build(self) -> np.ndarray:
        mask = np.triu(np.full((self.sequence_length, self.sequence_length), FP16_MASK_FLOOR, dtype=np.float16), k=1)
        return np.ascontiguousarray(mask.reshape(1, 1, self.sequence_length, self.sequence_length))


class CLIPEntry(nn.Model):
    def __init__(self, config: CLIPConfig, sequence_length: int) -> None:
        self.sequence_length = sequence_length
        self.hidden_size = config.hidden_size
        self.position_embedding = nn.Parameter(
            (sequence_length, config.hidden_size),
            binding=CheckpointBinding(
                "text_model.embeddings.position_embedding.weight",
                transforms=(TensorTransform.narrow(axis=0, start=0, length=sequence_length),),
            ),
        )

    def forward(self, inputs_embeds: Tensor) -> Tensor:
        pos = reshape(self.position_embedding.value(), (1, self.sequence_length, self.hidden_size))
        return add(inputs_embeds, pos)


class CLIPAttention(nn.Module):
    def __init__(self, config: CLIPConfig, sequence_length: int, bits: int) -> None:
        self.sequence_length = sequence_length
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bits=bits, bias=True)
        self.causal_mask = DerivedConstant(
            f"clip.causal_mask_{sequence_length}",
            (1, 1, sequence_length, sequence_length),
            "float16",
            CausalMaskConstant(sequence_length),
        )

    def forward(self, hidden: Tensor) -> Tensor:
        s, h, hd = self.sequence_length, self.heads, self.head_dim
        q = mul(transpose(reshape(self.q_proj(hidden), (1, s, h, hd)), (0, 2, 1, 3)), hd**-0.5)
        k = transpose(reshape(self.k_proj(hidden), (1, s, h, hd)), (0, 2, 3, 1))
        v = transpose(reshape(self.v_proj(hidden), (1, s, h, hd)), (0, 2, 1, 3))
        scores = add(matmul(q, k, precision=HMFP(8, 8)), self.causal_mask.value())
        probs = softmax(scores, dim=-1)
        pv_prec = HMFP(8, 8) if s % 64 == 0 else None
        attended = matmul(probs, v, precision=pv_prec)
        merged = reshape(transpose(attended, (0, 2, 1, 3)), (1, s, self.hidden_size))
        return self.out_proj(merged)


class CLIPMLP(nn.Module):
    def __init__(self, config: CLIPConfig, bits: int) -> None:
        self.hidden_act = config.hidden_act
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bits=bits, bias=True)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bits=bits, bias=True)

    def forward(self, hidden: Tensor) -> Tensor:
        projected = self.fc1(hidden)
        if self.hidden_act == "quick_gelu":
            activated = mul(projected, sigmoid(mul(projected, 1.702)))
        else:
            activated = gelu(projected, approximate=self.hidden_act == "gelu_new")
        return self.fc2(activated)


class CLIPLayer(nn.Model):
    def __init__(
        self,
        config: CLIPConfig,
        sequence_length: int,
        bits: int,
        *,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, force_fp32=True)
        self.self_attn = CLIPAttention(config, sequence_length, bits if attention_bits is None else attention_bits)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, force_fp32=True)
        self.mlp = CLIPMLP(config, bits if ffn_bits is None else ffn_bits)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.layer_norm1(hidden)))
        return add(hidden, self.mlp(self.layer_norm2(hidden)))


class CLIPHead(nn.Model):
    def __init__(self, config: CLIPConfig, bits: int) -> None:
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps, force_fp32=True)
        self.text_projection = nn.Linear(config.hidden_size, config.projection_dim, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {
                "final_layer_norm.weight": CheckpointBinding("text_model.final_layer_norm.weight"),
                "final_layer_norm.bias": CheckpointBinding("text_model.final_layer_norm.bias"),
                "text_projection.weight": CheckpointBinding("text_projection.weight"),
            }
        )

    def forward(self, hidden: Tensor, pooling_mask: Tensor) -> Tensor:
        normed = self.final_layer_norm(hidden)
        pooled = reduce_sum(mul(normed, pooling_mask), dim=1)
        return self.text_projection(pooled)


def build_clip(
    config: CLIPConfig,
    *,
    component: str,
    sequence_length: int = 77,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
) -> ComponentGraph:
    if sequence_length <= 0 or sequence_length > config.max_position_embeddings:
        raise ValueError("CLIP sequence_length must be within max_position_embeddings")
    builder = GraphBuilder(bits)
    entry = builder.stage(CLIPEntry(config, sequence_length))
    layer_model = CLIPLayer(config, sequence_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits)
    prefix_layers = builder.stage(layer_model, "text_model.encoder.layers", indices=range(config.num_hidden_layers - 1))
    last_layer = builder.stage(
        CLIPLayer(config, sequence_length, bits, attention_bits=attention_bits, ffn_bits=ffn_bits),
        "text_model.encoder.layers",
        indices=(config.num_hidden_layers - 1,),
    )
    head = builder.stage(CLIPHead(config, bits))

    inputs = {
        "inputs_embeds": tir.TensorSpec((1, sequence_length, config.hidden_size)),
        "pooling_mask": tir.TensorSpec((1, sequence_length, 1)),
    }
    graph = tir.GraphBuilder(inputs)
    inputs_embeds, pooling_mask = graph.inputs
    hidden = graph.call(entry, inputs_embeds, outputs=1)
    with graph.loop(config.num_hidden_layers - 1):
        hidden = graph.call(prefix_layers, hidden, outputs=(hidden,))
    penultimate = hidden
    final_hidden = graph.call(last_layer, penultimate, outputs=1)
    pooled = graph.call(head, final_hidden, pooling_mask, outputs=1)
    program = graph.build({"prompt_embeds": penultimate, "pooled_prompt_embeds": pooled})

    return builder.finish(
        f"{component}_seq{sequence_length}",
        component,
        program,
        inputs,
        {
            "prompt_embeds": tir.TensorSpec((1, sequence_length, config.hidden_size)),
            "pooled_prompt_embeds": tir.TensorSpec((1, config.projection_dim)),
        },
    )
