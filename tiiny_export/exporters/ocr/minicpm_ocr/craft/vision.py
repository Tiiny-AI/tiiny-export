"""Native Craft SigLIP vision encoder + 2x2 merger for MiniCPM-OCR."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    ProgramDefinition,
    Tensor,
    TensorTransform,
    add,
    component,
    define,
    gather,
    gelu,
    matmul,
    mul,
    nn,
    program,
    reshape,
    softmax,
    transpose,
)
from tiiny_craft.weights.registry import BindingRegistry


def _align64(value: int) -> int:
    return ((value + 63) // 64) * 64


def _make_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = True,
    bits: Literal[4, 8] | None = None,
) -> nn.Linear:
    if bits is None:
        return nn.Linear(in_features, out_features, bias=bias, precision=None)
    return nn.Linear(in_features, out_features, bias=bias, bits=bits)


@dataclass(frozen=True)
class MiniCPMOcrVisionConfig:
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    patch_size: int
    image_size: int
    num_channels: int
    layer_norm_eps: float
    out_hidden_size: int
    hidden_act: str = "gelu_pytorch_tanh"
    merger_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def aligned_head_dim(self) -> int:
        return _align64(self.head_dim)

    @property
    def aligned_attn_dim(self) -> int:
        return self.num_attention_heads * self.aligned_head_dim

    @property
    def aligned_intermediate_size(self) -> int:
        return _align64(self.intermediate_size)

    @property
    def num_positions(self) -> int:
        grid = self.image_size // self.patch_size
        return grid * grid

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> MiniCPMOcrVisionConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        vision = raw.get("vision_config")
        text = raw.get("text_config")
        if not isinstance(vision, dict) or not isinstance(text, dict):
            raise ValueError(f"{model_dir}: expected vision_config and text_config in config.json")
        return cls(
            num_hidden_layers=int(vision["num_hidden_layers"]),
            hidden_size=int(vision["hidden_size"]),
            intermediate_size=int(vision["intermediate_size"]),
            num_attention_heads=int(vision["num_attention_heads"]),
            patch_size=int(vision["patch_size"]),
            image_size=int(vision["image_size"]),
            num_channels=int(vision.get("num_channels", 3)),
            layer_norm_eps=float(vision.get("layer_norm_eps", 1e-6)),
            out_hidden_size=int(text["hidden_size"]),
            hidden_act=str(vision.get("hidden_act", "gelu_pytorch_tanh")),
        )

    def validate(self, *, capacity: int) -> None:
        if capacity <= 0 or capacity % 4:
            raise ValueError(f"vision capacity must be a positive multiple of 4, got {capacity}")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")


class MiniCPMOcrVisionStem(nn.Model):
    def __init__(self, config: MiniCPMOcrVisionConfig, *, capacity: int) -> None:
        self.capacity = capacity
        self.hidden_size = config.hidden_size
        self.patch_embedding = nn.Conv2d(
            config.num_channels,
            config.hidden_size,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
            precision=None,
        )
        self.position_embedding = nn.Parameter((config.num_positions, config.hidden_size))
        self.set_checkpoint_bindings(
            {
                "patch_embedding.weight": CheckpointBinding(
                    "model.vision_tower.embeddings.patch_embedding.weight", absolute=True
                ),
                "patch_embedding.bias": CheckpointBinding(
                    "model.vision_tower.embeddings.patch_embedding.bias", absolute=True
                ),
                "position_embedding": CheckpointBinding(
                    "model.vision_tower.embeddings.position_embedding.weight", absolute=True
                ),
            }
        )

    @component(checkpoint="")
    def forward(self, pixel_values: Tensor, position_ids: Tensor) -> Tensor:
        patches = self.patch_embedding(pixel_values)
        hidden = transpose(reshape(patches, (1, self.hidden_size, self.capacity)), (0, 2, 1))
        pos = gather(self.position_embedding.value(), position_ids, dim=0)
        return add(hidden, pos)


class MiniCPMOcrVisionAttention(nn.Module):
    def __init__(
        self,
        config: MiniCPMOcrVisionConfig,
        *,
        capacity: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.capacity = capacity
        self.num_heads = config.num_attention_heads
        self.head_dim = config.aligned_head_dim
        self.scale = 1.0 / math.sqrt(config.head_dim)
        hidden = config.hidden_size
        aligned_attn = config.aligned_attn_dim
        self.q_proj = _make_linear(hidden, aligned_attn, bias=True, bits=bits)
        self.k_proj = _make_linear(hidden, aligned_attn, bias=True, bits=bits)
        self.v_proj = _make_linear(hidden, aligned_attn, bias=True, bits=bits)
        self.out_proj = _make_linear(aligned_attn, hidden, bias=True, bits=bits)

        pad_head = config.aligned_head_dim - config.head_dim
        if pad_head > 0:
            raw_head = config.head_dim
            heads = config.num_attention_heads
            out_w_transforms = (
                TensorTransform("reshape", (heads, raw_head, hidden)),
                TensorTransform.pad(axis=1, before=0, after=pad_head),
                TensorTransform("reshape", (aligned_attn, hidden)),
            )
            out_b_transforms = (
                TensorTransform("reshape", (heads, raw_head)),
                TensorTransform.pad(axis=1, before=0, after=pad_head),
                TensorTransform("reshape", (aligned_attn,)),
            )
            in_w_transforms = (
                TensorTransform("reshape", (hidden, heads, raw_head)),
                TensorTransform.pad(axis=2, before=0, after=pad_head),
                TensorTransform("reshape", (hidden, aligned_attn)),
            )
            self.set_checkpoint_bindings(
                {
                    "q_proj.weight": CheckpointBinding("q_proj.weight", transforms=out_w_transforms),
                    "q_proj.bias": CheckpointBinding("q_proj.bias", transforms=out_b_transforms),
                    "k_proj.weight": CheckpointBinding("k_proj.weight", transforms=out_w_transforms),
                    "k_proj.bias": CheckpointBinding("k_proj.bias", transforms=out_b_transforms),
                    "v_proj.weight": CheckpointBinding("v_proj.weight", transforms=out_w_transforms),
                    "v_proj.bias": CheckpointBinding("v_proj.bias", transforms=out_b_transforms),
                    "out_proj.weight": CheckpointBinding("out_proj.weight", transforms=in_w_transforms),
                }
            )

    def forward(self, hidden: Tensor, attention_mask: Tensor) -> Tensor:
        c, h, d = self.capacity, self.num_heads, self.head_dim
        q = transpose(reshape(self.q_proj(hidden), (1, c, h, d)), (0, 2, 1, 3))
        k = transpose(reshape(self.k_proj(hidden), (1, c, h, d)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(hidden), (1, c, h, d)), (0, 2, 1, 3))
        scores = matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2)))
        scores = add(scores, attention_mask)
        weights = softmax(scores, dim=-1)
        out = reshape(transpose(matmul(weights, v), (0, 2, 1, 3)), (1, c, h * d))
        return self.out_proj(out)


class MiniCPMOcrVisionMLP(nn.Module):
    def __init__(
        self,
        config: MiniCPMOcrVisionConfig,
        *,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.approximate = config.hidden_act == "gelu_pytorch_tanh"
        hidden = config.hidden_size
        aligned_inter = config.aligned_intermediate_size
        self.fc1 = _make_linear(hidden, aligned_inter, bias=True, bits=bits)
        self.fc2 = _make_linear(aligned_inter, hidden, bias=True, bits=bits)
        pad_inter = aligned_inter - config.intermediate_size
        if pad_inter > 0:
            self.set_checkpoint_bindings(
                {
                    "fc1.weight": CheckpointBinding(
                        "fc1.weight", transforms=(TensorTransform.pad(axis=0, before=0, after=pad_inter),)
                    ),
                    "fc1.bias": CheckpointBinding(
                        "fc1.bias", transforms=(TensorTransform.pad(axis=0, before=0, after=pad_inter),)
                    ),
                    "fc2.weight": CheckpointBinding(
                        "fc2.weight", transforms=(TensorTransform.pad(axis=1, before=0, after=pad_inter),)
                    ),
                }
            )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.fc2(gelu(self.fc1(hidden), approximate=self.approximate))


class MiniCPMOcrVisionBlock(nn.Model):
    def __init__(
        self,
        config: MiniCPMOcrVisionConfig,
        *,
        capacity: int,
        attention_bits: Literal[4, 8] | None = None,
        ffn_bits: Literal[4, 8] | None = None,
    ) -> None:
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = MiniCPMOcrVisionAttention(config, capacity=capacity, bits=attention_bits)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = MiniCPMOcrVisionMLP(config, bits=ffn_bits)

    @component
    def forward(self, hidden: Tensor, attention_mask: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.layer_norm1(hidden), attention_mask))
        return add(hidden, self.mlp(self.layer_norm2(hidden)))


class MiniCPMOcrVisionMerger(nn.Model):
    def __init__(
        self,
        config: MiniCPMOcrVisionConfig,
        *,
        capacity: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.capacity = capacity
        self.merged_dim = config.hidden_size * 4
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.pre_norm = nn.LayerNorm(self.merged_dim, eps=config.merger_norm_eps)
        self.linear_1 = _make_linear(self.merged_dim, self.merged_dim, bias=True, bits=bits)
        self.linear_2 = _make_linear(self.merged_dim, config.out_hidden_size, bias=True, bits=bits)
        self.set_checkpoint_bindings(
            {
                "post_layernorm.weight": CheckpointBinding("model.vision_tower.post_layernorm.weight", absolute=True),
                "post_layernorm.bias": CheckpointBinding("model.vision_tower.post_layernorm.bias", absolute=True),
                "pre_norm.weight": CheckpointBinding("model.merger.mlp.0.pre_norm.weight", absolute=True),
                "pre_norm.bias": CheckpointBinding("model.merger.mlp.0.pre_norm.bias", absolute=True),
                "linear_1.weight": CheckpointBinding("model.merger.mlp.0.linear_1.weight", absolute=True),
                "linear_1.bias": CheckpointBinding("model.merger.mlp.0.linear_1.bias", absolute=True),
                "linear_2.weight": CheckpointBinding("model.merger.mlp.0.linear_2.weight", absolute=True),
                "linear_2.bias": CheckpointBinding("model.merger.mlp.0.linear_2.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        x = reshape(self.post_layernorm(hidden), (self.capacity // 4, self.merged_dim))
        return self.linear_2(gelu(self.linear_1(self.pre_norm(x)), approximate=False))


class MiniCPMOcrVisionModel(nn.Module):
    def __init__(
        self,
        config: MiniCPMOcrVisionConfig,
        *,
        capacity: int,
        attention_bits: Literal[4, 8] | None = None,
        ffn_bits: Literal[4, 8] | None = None,
    ) -> None:
        self.stem = MiniCPMOcrVisionStem(config, capacity=capacity)
        self.layers = nn.ModuleList(
            (
                MiniCPMOcrVisionBlock(
                    config,
                    capacity=capacity,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                )
                for _ in range(config.num_hidden_layers)
            ),
            checkpoint="model.vision_tower.encoder.layers",
        )
        self.merger = MiniCPMOcrVisionMerger(config, capacity=capacity, bits=ffn_bits)

    @program
    def forward(
        self,
        pixel_values: Tensor,
        position_ids: Tensor,
        attention_mask: Tensor,
    ) -> dict[str, Tensor]:
        hidden = self.stem(pixel_values, position_ids)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask)
        return {"image_embeds": self.merger(hidden)}


@dataclass(frozen=True)
class MiniCPMOcrVisionBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class MiniCPMOcrVisionGraph:
    config: MiniCPMOcrVisionConfig
    capacity: int
    attention_bits: Literal[4, 8] | None = None
    ffn_bits: Literal[4, 8] | None = None

    @cached_property
    def model(self) -> MiniCPMOcrVisionModel:
        self.config.validate(capacity=self.capacity)
        return MiniCPMOcrVisionModel(
            self.config,
            capacity=self.capacity,
            attention_bits=self.attention_bits,
            ffn_bits=self.ffn_bits,
        )

    @cached_property
    def definition(self) -> ProgramDefinition:
        p = self.config.patch_size
        return define(
            self.model,
            tir.TensorSpec((1, self.config.num_channels, p, self.capacity * p)),
            tir.TensorSpec((1, self.capacity), "int32"),
            tir.TensorSpec((1, 1, 1, self.capacity)),
        )

    def build(self) -> MiniCPMOcrVisionBuild:
        return MiniCPMOcrVisionBuild(self.definition.program, self.definition.weight_registry)
