"""Native Craft Qwen3-VL vision encoder for FireRed-OCR."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    ProgramDefinition,
    Tensor,
    TensorTransform,
    add,
    component,
    concat,
    define,
    gather,
    gelu,
    matmul,
    mul,
    nn,
    program,
    reduce_sum,
    reshape,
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
class FireRedOCRVisionConfig:
    depth: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    patch_size: int
    temporal_patch_size: int
    in_channels: int
    spatial_merge_size: int
    out_hidden_size: int
    num_position_embeddings: int
    deepstack_visual_indexes: tuple[int, ...]
    hidden_act: str = "gelu_pytorch_tanh"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def merge_unit(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def patch_input_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> FireRedOCRVisionConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        vision = raw.get("vision_config") or raw.get("visual_config")
        if not isinstance(vision, dict):
            raise ValueError(f"{model_dir}: missing vision_config in config.json")
        return cls(
            depth=int(vision["depth"]),
            hidden_size=int(vision["hidden_size"]),
            intermediate_size=int(vision["intermediate_size"]),
            num_heads=int(vision["num_heads"]),
            patch_size=int(vision["patch_size"]),
            temporal_patch_size=int(vision.get("temporal_patch_size", 2)),
            in_channels=int(vision.get("in_channels", 3)),
            spatial_merge_size=int(vision.get("spatial_merge_size", 2)),
            out_hidden_size=int(vision["out_hidden_size"]),
            num_position_embeddings=int(vision["num_position_embeddings"]),
            deepstack_visual_indexes=tuple(int(i) for i in vision.get("deepstack_visual_indexes", (5, 11, 17))),
            hidden_act=str(vision.get("hidden_act", "gelu_pytorch_tanh")),
        )

    def grid_dims(self, width: int, height: int) -> tuple[int, int, int, int]:
        if width <= 0 or height <= 0:
            raise ValueError(f"vision width/height must be positive, got {width}x{height}")
        if width % self.patch_size or height % self.patch_size:
            raise ValueError(f"vision size {width}x{height} must be divisible by patch_size={self.patch_size}")
        grid_h = height // self.patch_size
        grid_w = width // self.patch_size
        if grid_h % self.spatial_merge_size or grid_w % self.spatial_merge_size:
            raise ValueError(
                f"vision grid {grid_h}x{grid_w} must be divisible by spatial_merge_size={self.spatial_merge_size}"
            )
        seq_len = grid_h * grid_w
        return grid_h, grid_w, seq_len, max(grid_h, grid_w)

    def validate(self, *, width: int, height: int) -> None:
        self.grid_dims(width, height)
        if self.hidden_size % self.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if self.head_dim % 4:
            raise ValueError("vision head_dim must be divisible by 4 for 2D rotary embeddings")
        if len(self.deepstack_visual_indexes) != 3:
            raise ValueError(f"expected 3 deepstack layers, got {self.deepstack_visual_indexes}")


@dataclass(frozen=True)
class VisionRopeTable:
    """Precomputed 1D cos/sin table indexed by 2D patch coordinates."""

    max_grid_hw: int
    rotary_dim: int
    component: Literal["cos", "sin"]
    theta: float = 10000.0

    def build(self) -> np.ndarray:
        half = self.rotary_dim // 2
        inv_freq = 1.0 / (self.theta ** (np.arange(0, self.rotary_dim, 2, dtype=np.float32) / self.rotary_dim))
        positions = np.arange(self.max_grid_hw, dtype=np.float32)
        angles = np.outer(positions, inv_freq)
        assert angles.shape == (self.max_grid_hw, half)
        table = np.cos(angles) if self.component == "cos" else np.sin(angles)
        return np.ascontiguousarray(table.astype(np.float16))


class FireRedOCRVisionStem(nn.Model):
    def __init__(
        self,
        config: FireRedOCRVisionConfig,
        *,
        seq_len: int,
        max_grid_hw: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.seq_len = seq_len
        self.head_dim = config.head_dim
        self.rotary_dim = config.head_dim // 2
        self.proj = _make_linear(config.patch_input_dim, config.hidden_size, bias=True, bits=bits)
        self.pos_embed = nn.Parameter((config.num_position_embeddings, config.hidden_size))
        self.cos_table = DerivedConstant(
            "model.visual.rotary.cos",
            (max_grid_hw, self.rotary_dim // 2),
            "float16",
            VisionRopeTable(max_grid_hw=max_grid_hw, rotary_dim=self.rotary_dim, component="cos"),
        )
        self.sin_table = DerivedConstant(
            "model.visual.rotary.sin",
            (max_grid_hw, self.rotary_dim // 2),
            "float16",
            VisionRopeTable(max_grid_hw=max_grid_hw, rotary_dim=self.rotary_dim, component="sin"),
        )
        self.set_checkpoint_bindings(
            {
                "proj.weight": CheckpointBinding(
                    "model.visual.patch_embed.proj.weight",
                    transforms=(TensorTransform("reshape", (config.hidden_size, config.patch_input_dim)),),
                    absolute=True,
                ),
                "proj.bias": CheckpointBinding("model.visual.patch_embed.proj.bias", absolute=True),
                "pos_embed": CheckpointBinding("model.visual.pos_embed.weight", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(
        self,
        hidden_states: Tensor,
        pos_indices: Tensor,
        pos_weights: Tensor,
        rotary_pos_ids: Tensor,
        valid_patch_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        x = self.proj(hidden_states)
        pos = gather(self.pos_embed.value(), pos_indices, dim=0)
        pos = reduce_sum(mul(pos, reshape(pos_weights, (4, self.seq_len, 1))), dim=0)
        x = mul(add(x, pos), valid_patch_mask)

        cos_half = reshape(gather(self.cos_table.value(), rotary_pos_ids, dim=0), (self.seq_len, self.rotary_dim))
        sin_half = reshape(gather(self.sin_table.value(), rotary_pos_ids, dim=0), (self.seq_len, self.rotary_dim))
        cos = reshape(concat((cos_half, cos_half), dim=-1), (1, 1, self.seq_len, self.head_dim))
        sin = reshape(concat((sin_half, sin_half), dim=-1), (1, 1, self.seq_len, self.head_dim))
        return x, cos, sin


class FireRedOCRVisionAttention(nn.Module):
    def __init__(
        self,
        config: FireRedOCRVisionConfig,
        *,
        seq_len: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.seq_len = seq_len
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.hidden_size = config.hidden_size
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.qkv = _make_linear(config.hidden_size, 3 * config.hidden_size, bias=True, bits=bits)
        self.proj = _make_linear(config.hidden_size, config.hidden_size, bias=True, bits=bits)
        self.rope = nn.RoPE()

    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        attention_mask: Tensor,
    ) -> Tensor:
        s, h, d = self.seq_len, self.num_heads, self.head_dim
        qkv = transpose(reshape(self.qkv(hidden), (s, 3, h, d)), (1, 2, 0, 3))
        q = self.rope(Slice(0, 0, 1)(qkv), cos, sin)
        k = self.rope(Slice(0, 1, 2)(qkv), cos, sin)
        v = Slice(0, 2, 3)(qkv)
        scores = matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2)))
        scores = add(scores, attention_mask)
        weights = softmax(scores, dim=-1)
        out = matmul(weights, v)
        out = reshape(transpose(out, (0, 2, 1, 3)), (s, self.hidden_size))
        return self.proj(out)


class FireRedOCRVisionMLP(nn.Module):
    def __init__(
        self,
        config: FireRedOCRVisionConfig,
        *,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.approximate = config.hidden_act == "gelu_pytorch_tanh"
        self.linear_fc1 = _make_linear(config.hidden_size, config.intermediate_size, bias=True, bits=bits)
        self.linear_fc2 = _make_linear(config.intermediate_size, config.hidden_size, bias=True, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.linear_fc2(gelu(self.linear_fc1(hidden), approximate=self.approximate))


class FireRedOCRVisionBlock(nn.Model):
    def __init__(
        self,
        config: FireRedOCRVisionConfig,
        *,
        seq_len: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = FireRedOCRVisionAttention(config, seq_len=seq_len, bits=bits)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.mlp = FireRedOCRVisionMLP(config, bits=bits)

    @component
    def forward(
        self,
        hidden: Tensor,
        cos: Tensor,
        sin: Tensor,
        attention_mask: Tensor,
        valid_patch_mask: Tensor,
    ) -> Tensor:
        hidden = add(hidden, self.attn(self.norm1(hidden), cos, sin, attention_mask))
        hidden = add(hidden, self.mlp(self.norm2(hidden)))
        return mul(hidden, valid_patch_mask)


class FireRedOCRVisionMerger(nn.Model):
    def __init__(
        self,
        config: FireRedOCRVisionConfig,
        *,
        seq_len: int,
        use_postshuffle_norm: bool,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.use_postshuffle_norm = use_postshuffle_norm
        self.merged_dim = config.hidden_size * config.merge_unit
        self.merged_tokens = seq_len // config.merge_unit
        norm_dim = self.merged_dim if use_postshuffle_norm else config.hidden_size
        self.norm = nn.LayerNorm(norm_dim, eps=1e-6)
        self.linear_fc1 = _make_linear(self.merged_dim, self.merged_dim, bias=True, bits=bits)
        self.linear_fc2 = _make_linear(self.merged_dim, config.out_hidden_size, bias=True, bits=bits)

    @component
    def forward(self, hidden: Tensor) -> Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(reshape(hidden, (self.merged_tokens, self.merged_dim)))
        else:
            x = reshape(self.norm(hidden), (self.merged_tokens, self.merged_dim))
        return self.linear_fc2(gelu(self.linear_fc1(x), approximate=False))


class FireRedOCRVisionModel(nn.Module):
    def __init__(
        self,
        config: FireRedOCRVisionConfig,
        *,
        width: int,
        height: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        _, _, seq_len, max_grid_hw = config.grid_dims(width, height)
        self.config = config
        self.seq_len = seq_len
        self.max_grid_hw = max_grid_hw
        self.stem = FireRedOCRVisionStem(config, seq_len=seq_len, max_grid_hw=max_grid_hw, bits=bits)
        self.blocks = nn.ModuleList(
            (FireRedOCRVisionBlock(config, seq_len=seq_len, bits=bits) for _ in range(config.depth)),
            checkpoint="model.visual.blocks",
        )
        self.deepstack_merger_list = nn.ModuleList(
            (
                FireRedOCRVisionMerger(config, seq_len=seq_len, use_postshuffle_norm=True, bits=bits)
                for _ in config.deepstack_visual_indexes
            ),
            checkpoint="model.visual.deepstack_merger_list",
        )
        self.merger = FireRedOCRVisionMerger(config, seq_len=seq_len, use_postshuffle_norm=False, bits=bits)
        self.merger.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("model.visual.merger.norm.weight", absolute=True),
                "norm.bias": CheckpointBinding("model.visual.merger.norm.bias", absolute=True),
                "linear_fc1.weight": CheckpointBinding("model.visual.merger.linear_fc1.weight", absolute=True),
                "linear_fc1.bias": CheckpointBinding("model.visual.merger.linear_fc1.bias", absolute=True),
                "linear_fc2.weight": CheckpointBinding("model.visual.merger.linear_fc2.weight", absolute=True),
                "linear_fc2.bias": CheckpointBinding("model.visual.merger.linear_fc2.bias", absolute=True),
            }
        )

    @program
    def forward(
        self,
        hidden_states: Tensor,
        pos_indices: Tensor,
        pos_weights: Tensor,
        rotary_pos_ids: Tensor,
        attention_mask: Tensor,
        valid_patch_mask: Tensor,
    ) -> dict[str, Tensor]:
        hidden, cos, sin = self.stem(hidden_states, pos_indices, pos_weights, rotary_pos_ids, valid_patch_mask)
        ds_index_map = {layer_idx: ds_idx for ds_idx, layer_idx in enumerate(self.config.deepstack_visual_indexes)}
        deepstack: list[Tensor] = []
        for layer_idx, block in enumerate(self.blocks):
            hidden = block(hidden, cos, sin, attention_mask, valid_patch_mask)
            if layer_idx in ds_index_map:
                deepstack.append(self.deepstack_merger_list[ds_index_map[layer_idx]](hidden))
        pooler_output = self.merger(hidden)
        outputs: dict[str, Tensor] = {"pooler_output": pooler_output}
        for idx, feat in enumerate(deepstack):
            outputs[f"deepstack_features_{idx}"] = feat
        return outputs


@dataclass(frozen=True)
class FireRedOCRVisionBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class FireRedOCRVisionGraph:
    config: FireRedOCRVisionConfig
    width: int
    height: int
    bits: Literal[4, 8] | None = None

    @cached_property
    def model(self) -> FireRedOCRVisionModel:
        self.config.validate(width=self.width, height=self.height)
        return FireRedOCRVisionModel(self.config, width=self.width, height=self.height, bits=self.bits)

    @cached_property
    def definition(self) -> ProgramDefinition:
        _, _, seq_len, _ = self.config.grid_dims(self.width, self.height)
        return define(
            self.model,
            tir.TensorSpec((seq_len, self.config.patch_input_dim)),
            tir.TensorSpec((4, seq_len), "int32"),
            tir.TensorSpec((4, seq_len)),
            tir.TensorSpec((seq_len, 2), "int32"),
            tir.TensorSpec((1, 1, 1, seq_len)),
            tir.TensorSpec((seq_len, 1)),
        )

    def build(self) -> FireRedOCRVisionBuild:
        return FireRedOCRVisionBuild(self.definition.program, self.definition.weight_registry)
