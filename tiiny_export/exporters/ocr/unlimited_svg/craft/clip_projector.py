"""Native Craft CLIP-L-14-224 vision encoder and linear projector for Unlimited-SVG."""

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
    concat,
    define,
    matmul,
    mul,
    nn,
    program,
    reshape,
    sigmoid,
    softmax,
    transpose,
)
from tiiny_craft.ops.tensor import Slice
from tiiny_craft.weights.registry import BindingRegistry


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
class UnlimitedSVGCLIPConfig:
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    layer_norm_eps: float = 1e-5
    projector_input_dim: int = 2048
    projector_output_dim: int = 1280
    projector_type: str = "linear"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> UnlimitedSVGCLIPConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        vision = raw.get("vision_config") or {}
        clip = (vision.get("width") or {}).get("clip-l-14-224") or {}
        proj = raw.get("projector_config") or {}
        hidden_size = int(clip.get("width", 1024))
        mlp_ratio = float(vision.get("mlp_ratio", 4.0))
        intermediate_size = 4096 if hidden_size == 1024 else int(round(hidden_size * mlp_ratio))
        return cls(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=int(clip.get("layers", 24)),
            num_attention_heads=int(clip.get("heads", 16)),
            layer_norm_eps=1e-5,
            projector_input_dim=int(proj.get("input_dim", hidden_size * 2)),
            projector_output_dim=int(proj.get("n_embed", 1280)),
            projector_type=str(proj.get("projector_type", "linear")),
        )

    def validate(self, *, grid_size: int) -> None:
        if grid_size < 1:
            raise ValueError(f"CLIP grid_size must be positive, got {grid_size}")
        if self.projector_type != "linear":
            raise ValueError(f"Unlimited-SVG CLIP projector expects linear type, got {self.projector_type!r}")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("CLIP hidden_size must be divisible by num_attention_heads")
        if self.projector_input_dim != self.hidden_size * 2:
            raise ValueError("CLIP projector_input_dim must equal 2 * hidden_size")


class UnlimitedSVGCLIPStem(nn.Model):
    def __init__(self, config: UnlimitedSVGCLIPConfig, *, grid_size: int) -> None:
        self.hidden_size = config.hidden_size
        self.grid_tokens = grid_size * grid_size
        self.class_embedding = nn.Parameter((1, 1, config.hidden_size))
        self._pos_embed_attr = f"pos_embed_{grid_size}"
        setattr(self, self._pos_embed_attr, nn.Parameter((1, 1 + self.grid_tokens, config.hidden_size)))
        self.pre_layrnorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.set_checkpoint_bindings(
            {
                "class_embedding": CheckpointBinding(
                    "model.vision_model.embeddings.class_embedding",
                    transforms=(TensorTransform("reshape", (1, 1, config.hidden_size)),),
                    absolute=True,
                ),
                self._pos_embed_attr: CheckpointBinding(
                    f"model.vision_model.embeddings.position_embedding.resized.{grid_size}",
                    absolute=True,
                ),
                "pre_layrnorm.weight": CheckpointBinding("model.vision_model.pre_layrnorm.weight", absolute=True),
                "pre_layrnorm.bias": CheckpointBinding("model.vision_model.pre_layrnorm.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, sam_features: Tensor) -> tuple[Tensor, Tensor]:
        sam_tokens = transpose(reshape(sam_features, (1, self.hidden_size, self.grid_tokens)), (0, 2, 1))
        cls_token = Slice(1, 0, 1)(self.class_embedding.value())
        embeddings = concat((cls_token, sam_tokens), dim=1)
        hidden = self.pre_layrnorm(add(embeddings, getattr(self, self._pos_embed_attr).value()))
        return hidden, sam_tokens


class UnlimitedSVGCLIPAttention(nn.Module):
    def __init__(
        self,
        config: UnlimitedSVGCLIPConfig,
        *,
        seq_len: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.seq_len = seq_len
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv_proj = _make_linear(config.hidden_size, 3 * config.hidden_size, bias=True, bits=bits)
        self.out_proj = _make_linear(config.hidden_size, config.hidden_size, bias=True, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        s, h, d, c = self.seq_len, self.num_heads, self.head_dim, self.hidden_size
        qkv = self.qkv_proj(hidden)
        q = transpose(reshape(Slice(2, 0, c)(qkv), (1, s, h, d)), (0, 2, 1, 3))
        k = transpose(reshape(Slice(2, c, 2 * c)(qkv), (1, s, h, d)), (0, 2, 1, 3))
        v = transpose(reshape(Slice(2, 2 * c, 3 * c)(qkv), (1, s, h, d)), (0, 2, 1, 3))
        scores = matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2)))
        weights = softmax(scores, dim=-1)
        out = reshape(transpose(matmul(weights, v), (0, 2, 1, 3)), (1, s, c))
        return self.out_proj(out)


class UnlimitedSVGCLIPFeedForward(nn.Module):
    def __init__(self, config: UnlimitedSVGCLIPConfig, *, bits: Literal[4, 8] | None = None) -> None:
        self.fc1 = _make_linear(config.hidden_size, config.intermediate_size, bias=True, bits=bits)
        self.fc2 = _make_linear(config.intermediate_size, config.hidden_size, bias=True, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        x = self.fc1(hidden)
        return self.fc2(mul(x, sigmoid(mul(x, 1.702))))


class UnlimitedSVGCLIPBlock(nn.Model):
    def __init__(
        self,
        config: UnlimitedSVGCLIPConfig,
        *,
        seq_len: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = UnlimitedSVGCLIPAttention(config, seq_len=seq_len, bits=bits)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = UnlimitedSVGCLIPFeedForward(config, bits=bits)

    @component
    def forward(self, hidden: Tensor) -> Tensor:
        hidden = add(hidden, self.self_attn(self.layer_norm1(hidden)))
        return add(hidden, self.mlp(self.layer_norm2(hidden)))


class UnlimitedSVGProjectorHead(nn.Model):
    def __init__(
        self,
        config: UnlimitedSVGCLIPConfig,
        *,
        grid_tokens: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.grid_tokens = grid_tokens
        self.layers = _make_linear(config.projector_input_dim, config.projector_output_dim, bias=True, bits=bits)
        self.set_checkpoint_bindings(
            {
                "layers.weight": CheckpointBinding("model.projector.layers.weight", absolute=True),
                "layers.bias": CheckpointBinding("model.projector.layers.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor, sam_tokens: Tensor) -> Tensor:
        clip_patches = Slice(1, 1, 1 + self.grid_tokens)(hidden)
        merged = concat((clip_patches, sam_tokens), dim=2)
        return self.layers(merged)


class UnlimitedSVGCLIPModel(nn.Module):
    def __init__(
        self,
        config: UnlimitedSVGCLIPConfig,
        *,
        grid_size: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        seq_len = 1 + grid_size * grid_size
        self.stem = UnlimitedSVGCLIPStem(config, grid_size=grid_size)
        self.layers = nn.ModuleList(
            (UnlimitedSVGCLIPBlock(config, seq_len=seq_len, bits=bits) for _ in range(config.num_hidden_layers)),
            checkpoint="model.vision_model.transformer.layers",
        )
        self.head = UnlimitedSVGProjectorHead(config, grid_tokens=grid_size * grid_size, bits=bits)

    @program
    def forward(self, sam_features: Tensor) -> dict[str, Tensor]:
        hidden, sam_tokens = self.stem(sam_features)
        for layer in self.layers:
            hidden = layer(hidden)
        return {"image_embeds": self.head(hidden, sam_tokens)}


@dataclass(frozen=True)
class UnlimitedSVGCLIPBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class UnlimitedSVGCLIPGraph:
    config: UnlimitedSVGCLIPConfig
    image_size: int
    bits: Literal[4, 8] | None = None

    @property
    def grid_size(self) -> int:
        if self.image_size % 64:
            raise ValueError(f"CLIP projector image_size must be divisible by 64, got {self.image_size}")
        return self.image_size // 64

    @cached_property
    def model(self) -> UnlimitedSVGCLIPModel:
        self.config.validate(grid_size=self.grid_size)
        return UnlimitedSVGCLIPModel(self.config, grid_size=self.grid_size, bits=self.bits)

    @cached_property
    def definition(self) -> ProgramDefinition:
        sam_features = tir.TensorSpec((1, self.config.hidden_size, self.grid_size, self.grid_size))
        return define(self.model, sam_features)

    def build(self) -> UnlimitedSVGCLIPBuild:
        return UnlimitedSVGCLIPBuild(self.definition.program, self.definition.weight_registry)
