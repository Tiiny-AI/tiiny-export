"""Shared dynamic single-bucket Craft ViT builder for Gemma 4 / Gemma 4-E (encoder & unified)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    RMSNorm,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    full,
    gelu,
    greater,
    matmul,
    maximum,
    minimum,
    mul,
    nn,
    reshape,
    sub,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.artifacts import LookupAsset
from tiiny_export.exporters.common.craft.attention import (
    StaticAttentionStage,
    pack_kv_if_hmfp8,
    qkv_workspace_specs,
)
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.common.craft.pipeline import (
    CraftExportPipeline,
    CraftGraphSpec,
    default_cpp_v2_build_options,
    format_graph_name,
)
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers


def _make_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = False,
    bits: Literal[4, 8] | None = None,
) -> nn.Linear:
    if bits is None or in_features % 64 != 0 or out_features % 64 != 0:
        return nn.Linear(in_features, out_features, bias=bias, precision=None)
    return nn.Linear(in_features, out_features, bias=bias, bits=bits)


@dataclass(frozen=True)
class _OnesTable:
    width: int
    active: int

    def build(self) -> np.ndarray:
        arr = np.zeros((self.width,), dtype=np.float16)
        arr[: self.active] = np.float16(1.0)
        return arr


@dataclass(frozen=True)
class Gemma4DynamicVisionConfig:
    architecture: Literal["encoder", "unified"]
    hidden_size: int
    out_hidden_size: int
    patch_size: int
    pooling_kernel_size: int
    rms_norm_eps: float = 1e-6
    patch_capacity: int = 1280
    output_capacity: int = 192
    # Encoder fields
    intermediate_size: int = 0
    num_heads: int = 0
    num_kv_heads: int = 0
    head_dim: int = 64
    num_hidden_layers: int = 0
    position_embedding_size: int = 10240
    standardize: bool = False
    use_clipped_linears: bool = False
    hidden_act: str = "gelu_pytorch_tanh"
    in_channels: int = 3
    # Unified fields
    mm_embed_dim: int = 0
    mm_posemb_size: int = 1120

    @property
    def aligned_head_dim(self) -> int:
        return ((self.head_dim + 63) // 64) * 64

    @property
    def aligned_intermediate_size(self) -> int:
        return ((self.intermediate_size + 63) // 64) * 64

    @property
    def patch_input_dim(self) -> int:
        if self.architecture == "unified":
            return self.in_channels * (self.patch_size * self.pooling_kernel_size) ** 2
        return self.in_channels * self.patch_size * self.patch_size

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, *, max_soft_tokens: int = 140) -> Gemma4DynamicVisionConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        vision = raw.get("vision_config")
        text = raw.get("text_config")
        if not isinstance(vision, dict) or not isinstance(text, dict):
            raise ValueError(f"{model_dir}: expected vision_config and text_config in config.json")
        out_hidden = int(text["hidden_size"])
        if vision.get("model_type") == "gemma4_unified_vision":
            mm_dim = int(vision["mm_embed_dim"])
            patch_size = int(vision["patch_size"])
            pool = int(vision["pooling_kernel_size"])
            # 1D FP16 valid_patch_mask requires 128-element (256-byte) alignment to match HMCC block storage.
            cap = ((max_soft_tokens + 127) // 128) * 128
            return cls(
                architecture="unified",
                hidden_size=mm_dim,
                out_hidden_size=out_hidden,
                patch_size=patch_size,
                pooling_kernel_size=pool,
                rms_norm_eps=float(vision.get("rms_norm_eps", 1e-6)),
                patch_capacity=cap,
                output_capacity=cap,
                mm_embed_dim=mm_dim,
                mm_posemb_size=int(vision["mm_posemb_size"]),
            )
        pool = int(vision["pooling_kernel_size"])
        patch_cap = ((max_soft_tokens * pool * pool + 63) // 64) * 64
        out_cap = ((max_soft_tokens + 63) // 64) * 64
        return cls(
            architecture="encoder",
            hidden_size=int(vision["hidden_size"]),
            out_hidden_size=out_hidden,
            patch_size=int(vision["patch_size"]),
            pooling_kernel_size=pool,
            rms_norm_eps=float(vision.get("rms_norm_eps", 1e-6)),
            patch_capacity=patch_cap,
            output_capacity=out_cap,
            intermediate_size=int(vision["intermediate_size"]),
            num_heads=int(vision["num_attention_heads"]),
            num_kv_heads=int(vision.get("num_key_value_heads", vision["num_attention_heads"])),
            head_dim=int(vision["head_dim"]),
            num_hidden_layers=int(vision["num_hidden_layers"]),
            position_embedding_size=int(vision.get("position_embedding_size", 10240)),
            standardize=bool(vision.get("standardize", False)),
            use_clipped_linears=bool(vision.get("use_clipped_linears", False)),
            hidden_act=str(vision.get("hidden_act", vision.get("hidden_activation", "gelu_pytorch_tanh"))),
        )


def _rope_source_indices(head_dim: int) -> tuple[int, ...]:
    quarter = head_dim // 4
    return tuple(
        idx
        for start in (0, 2 * quarter, quarter, 3 * quarter)
        for idx in range(start, start + quarter)
    )


class Gemma4VisionEntry(nn.Model):
    def __init__(self, config: Gemma4DynamicVisionConfig, window: int, bits: int | None) -> None:
        self.window = window
        self.pos_size = config.position_embedding_size
        self.width = config.hidden_size
        self.input_proj = _make_linear(config.patch_input_dim, config.hidden_size, bias=False, bits=bits)
        self.x_emb = nn.Embedding(self.pos_size, self.width)
        self.y_emb = nn.Embedding(self.pos_size, self.width)
        prefix = "model.vision_tower.patch_embedder"
        self.set_checkpoint_bindings(
            {
                "input_proj.weight": CheckpointBinding(f"{prefix}.input_proj.weight", absolute=True),
                "x_emb.weight": CheckpointBinding(
                    f"{prefix}.position_embedding_table",
                    (
                        TensorTransform.narrow(axis=0, start=0, length=1),
                        TensorTransform("reshape", (self.pos_size, self.width)),
                    ),
                    absolute=True,
                ),
                "y_emb.weight": CheckpointBinding(
                    f"{prefix}.position_embedding_table",
                    (
                        TensorTransform.narrow(axis=0, start=1, length=1),
                        TensorTransform("reshape", (self.pos_size, self.width)),
                    ),
                    absolute=True,
                ),
            }
        )

    def forward(self, pixels: Tensor, pos_x: Tensor, pos_y: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.window, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        pixels = where(keep, pixels, zero)
        scaled = mul(sub(pixels, 0.5), 2.0)
        pos = add(self.x_emb(pos_x), self.y_emb(pos_y))
        return where(keep, add(self.input_proj(scaled), pos), zero)


class Gemma4EncoderClippableLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        use_clip: bool,
        bits: int | None,
    ) -> None:
        self.use_clip = use_clip
        self.linear = _make_linear(in_features, out_features, bias=False, bits=bits)
        if use_clip:
            self.input_min = nn.Parameter((1,))
            self.input_max = nn.Parameter((1,))
            self.output_min = nn.Parameter((1,))
            self.output_max = nn.Parameter((1,))

    def forward(self, x: Tensor) -> Tensor:
        if self.use_clip:
            x = minimum(maximum(x, self.input_min.value()), self.input_max.value())
        y = self.linear(x)
        if self.use_clip:
            y = minimum(maximum(y, self.output_min.value()), self.output_max.value())
        return y


def _gemma4_qk_weight_transforms(
    heads: int, raw_dim: int, aligned_dim: int, hidden: int
) -> tuple[TensorTransform, ...]:
    source = _rope_source_indices(raw_dim)
    flat_source = tuple(h * raw_dim + idx for h in range(heads) for idx in source)
    transforms: list[TensorTransform] = [TensorTransform.take(axis=0, indices=flat_source)]
    pad_half = (aligned_dim - raw_dim) // 2
    if pad_half > 0:
        transforms.extend(
            [
                TensorTransform("reshape", (heads, 2, raw_dim // 2, hidden)),
                TensorTransform.pad(axis=2, before=0, after=pad_half),
                TensorTransform("reshape", (heads * aligned_dim, hidden)),
            ]
        )
    return tuple(transforms)


def _gemma4_qk_norm_transforms(raw_dim: int, aligned_dim: int) -> tuple[TensorTransform, ...]:
    source = _rope_source_indices(raw_dim)
    transforms: list[TensorTransform] = [TensorTransform.take(axis=0, indices=source)]
    pad_half = (aligned_dim - raw_dim) // 2
    if pad_half > 0:
        transforms.extend(
            [
                TensorTransform("reshape", (2, raw_dim // 2)),
                TensorTransform.pad(axis=1, before=0, after=pad_half),
                TensorTransform("reshape", (aligned_dim,)),
            ]
        )
    return tuple(transforms)


class Gemma4VisionProjection(nn.Model):
    def __init__(
        self,
        config: Gemma4DynamicVisionConfig,
        window: int,
        bits: int | None,
        kv_precision: str,
    ) -> None:
        self.window = window
        self.heads = config.num_heads
        self.kv_heads = config.num_kv_heads
        self.raw_dim = config.head_dim
        self.head_dim = config.aligned_head_dim
        self.compensation = (self.raw_dim / self.head_dim) ** 0.5
        self.kv_precision = kv_precision

        scaled_eps = config.rms_norm_eps * (self.raw_dim / self.head_dim)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        clip_en = config.use_clipped_linears
        self.q_proj = Gemma4EncoderClippableLinear(
            config.hidden_size, self.heads * self.head_dim, use_clip=clip_en, bits=bits
        )
        self.k_proj = Gemma4EncoderClippableLinear(
            config.hidden_size, self.kv_heads * self.head_dim, use_clip=clip_en, bits=bits
        )
        self.v_proj = Gemma4EncoderClippableLinear(
            config.hidden_size, self.kv_heads * self.head_dim, use_clip=clip_en, bits=bits
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=scaled_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=scaled_eps)
        self.v_norm = RMSNorm(self.head_dim, eps=scaled_eps)
        self.v_ones = DerivedConstant(
            f"gemma4.v_ones.{self.head_dim}.{self.raw_dim}",
            (self.head_dim,),
            "float16",
            _OnesTable(self.head_dim, self.raw_dim),
        )
        self.rope = RoPE()

        bindings: dict[str, CheckpointBinding] = {
            "q_proj.linear.weight": CheckpointBinding(
                "self_attn.q_proj.linear.weight",
                _gemma4_qk_weight_transforms(self.heads, self.raw_dim, self.head_dim, config.hidden_size),
            ),
            "k_proj.linear.weight": CheckpointBinding(
                "self_attn.k_proj.linear.weight",
                _gemma4_qk_weight_transforms(self.kv_heads, self.raw_dim, self.head_dim, config.hidden_size),
            ),
            "q_norm.weight": CheckpointBinding(
                "self_attn.q_norm.weight",
                _gemma4_qk_norm_transforms(self.raw_dim, self.head_dim),
            ),
            "k_norm.weight": CheckpointBinding(
                "self_attn.k_norm.weight",
                _gemma4_qk_norm_transforms(self.raw_dim, self.head_dim),
            ),
        }
        pad_v = self.head_dim - self.raw_dim
        if pad_v > 0:
            v_trans = (
                TensorTransform("reshape", (self.kv_heads, self.raw_dim, config.hidden_size)),
                TensorTransform.pad(axis=1, before=0, after=pad_v),
                TensorTransform("reshape", (self.kv_heads * self.head_dim, config.hidden_size)),
            )
            bindings["v_proj.linear.weight"] = CheckpointBinding("self_attn.v_proj.linear.weight", v_trans)
        else:
            bindings["v_proj.linear.weight"] = CheckpointBinding("self_attn.v_proj.linear.weight")
        if clip_en:
            scalar_to_1d = (TensorTransform("reshape", (1,)),)
            for pname in ("q_proj", "k_proj", "v_proj"):
                for buf in ("input_min", "input_max", "output_min", "output_max"):
                    bindings[f"{pname}.{buf}"] = CheckpointBinding(f"self_attn.{pname}.{buf}", scalar_to_1d)
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        keep_4d = reshape(greater(valid, 0.0), (1, 1, self.window, 1))
        normed = self.input_layernorm(hidden)

        q = reshape(self.q_proj(normed), (1, self.window, self.heads, self.head_dim))
        k = reshape(self.k_proj(normed), (1, self.window, self.kv_heads, self.head_dim))
        v = reshape(self.v_proj(normed), (1, self.window, self.kv_heads, self.head_dim))

        cos_b = transpose(cosine, (0, 2, 1, 3))
        sin_b = transpose(sine, (0, 2, 1, 3))
        q = self.rope(self.q_norm(q), cos_b, sin_b)
        k = self.rope(self.k_norm(k), cos_b, sin_b)
        v = self.v_norm(v, self.v_ones.value())
        if self.compensation != 1.0:
            q = mul(q, self.compensation)
            k = mul(k, self.compensation)
            v = mul(v, self.compensation)
        q = transpose(q, (0, 2, 1, 3))
        k = transpose(k, (0, 2, 1, 3))
        v = transpose(v, (0, 2, 1, 3))
        if self.kv_heads != self.heads:
            repeats = self.heads // self.kv_heads
            from tiiny_craft import repeat_interleave

            k = repeat_interleave(k, repeats, dim=1)
            v = repeat_interleave(v, repeats, dim=1)
        zero_4d = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep_4d, k, zero_4d), where(keep_4d, v, zero_4d), kv_precision=self.kv_precision)
        return q, k, v


class Gemma4VisionPostAttention(nn.Model):
    def __init__(self, config: Gemma4DynamicVisionConfig, window: int, bits: int | None) -> None:
        self.window = window
        self.inner = config.num_heads * config.aligned_head_dim
        self.approximate = config.hidden_act == "gelu_pytorch_tanh"
        clip_en = config.use_clipped_linears

        self.o_proj = Gemma4EncoderClippableLinear(self.inner, config.hidden_size, use_clip=clip_en, bits=bits)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        padded_inter = config.aligned_intermediate_size
        self.gate_proj = Gemma4EncoderClippableLinear(config.hidden_size, padded_inter, use_clip=clip_en, bits=bits)
        self.up_proj = Gemma4EncoderClippableLinear(config.hidden_size, padded_inter, use_clip=clip_en, bits=bits)
        self.down_proj = Gemma4EncoderClippableLinear(padded_inter, config.hidden_size, use_clip=clip_en, bits=bits)
        self.post_feedforward_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        bindings: dict[str, CheckpointBinding] = {}
        pad_o = config.aligned_head_dim - config.head_dim
        if pad_o > 0:
            bindings["o_proj.linear.weight"] = CheckpointBinding(
                "self_attn.o_proj.linear.weight",
                (
                    TensorTransform("reshape", (config.hidden_size, config.num_heads, config.head_dim)),
                    TensorTransform.pad(axis=2, before=0, after=pad_o),
                    TensorTransform("reshape", (config.hidden_size, self.inner)),
                ),
            )
        else:
            bindings["o_proj.linear.weight"] = CheckpointBinding("self_attn.o_proj.linear.weight")
        pad_inter = padded_inter - config.intermediate_size
        if pad_inter > 0:
            bindings["gate_proj.linear.weight"] = CheckpointBinding(
                "mlp.gate_proj.linear.weight", (TensorTransform.pad(axis=0, before=0, after=pad_inter),)
            )
            bindings["up_proj.linear.weight"] = CheckpointBinding(
                "mlp.up_proj.linear.weight", (TensorTransform.pad(axis=0, before=0, after=pad_inter),)
            )
            bindings["down_proj.linear.weight"] = CheckpointBinding(
                "mlp.down_proj.linear.weight", (TensorTransform.pad(axis=1, before=0, after=pad_inter),)
            )
        else:
            bindings["gate_proj.linear.weight"] = CheckpointBinding("mlp.gate_proj.linear.weight")
            bindings["up_proj.linear.weight"] = CheckpointBinding("mlp.up_proj.linear.weight")
            bindings["down_proj.linear.weight"] = CheckpointBinding("mlp.down_proj.linear.weight")
        if clip_en:
            scalar_to_1d = (TensorTransform("reshape", (1,)),)
            for mod, cp in (
                ("o_proj", "self_attn.o_proj"),
                ("gate_proj", "mlp.gate_proj"),
                ("up_proj", "mlp.up_proj"),
                ("down_proj", "mlp.down_proj"),
            ):
                for buf in ("input_min", "input_max", "output_min", "output_max"):
                    bindings[f"{mod}.{buf}"] = CheckpointBinding(f"{cp}.{buf}", scalar_to_1d)
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, context: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.window, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        context = where(reshape(keep, (1, 1, self.window, 1)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        attn = self.o_proj(reshape(transpose(context, (0, 2, 1, 3)), (self.window, self.inner)))
        hidden = add(hidden, self.post_attention_layernorm(attn))
        ff_in = self.pre_feedforward_layernorm(hidden)
        ff = self.down_proj(mul(gelu(self.gate_proj(ff_in), approximate=self.approximate), self.up_proj(ff_in)))
        return where(keep, add(hidden, self.post_feedforward_layernorm(ff)), zero)


class Gemma4VisionPoolHead(nn.Model):
    def __init__(self, config: Gemma4DynamicVisionConfig, capacity: int, bits: int | None) -> None:
        self.capacity = capacity
        self.width = config.hidden_size
        self.root_hidden = config.hidden_size**0.5
        self.standardize = config.standardize
        if config.standardize:
            self.std_bias = nn.Parameter((self.width,))
            self.std_scale = nn.Parameter((self.width,))
        self.pre_proj_norm = RMSNorm(self.width, eps=config.rms_norm_eps)
        self.ones = DerivedConstant(
            f"gemma4.embed_ones.{self.width}",
            (self.width,),
            "float16",
            _OnesTable(self.width, self.width),
        )
        self.embedding_projection = _make_linear(self.width, config.out_hidden_size, bias=False, bits=bits)
        bindings = {
            "embedding_projection.weight": CheckpointBinding(
                "model.embed_vision.embedding_projection.weight", absolute=True
            ),
        }
        if config.standardize:
            bindings["std_bias"] = CheckpointBinding("model.vision_tower.std_bias", absolute=True)
            bindings["std_scale"] = CheckpointBinding("model.vision_tower.std_scale", absolute=True)
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, pooling_weights: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (1, self.capacity, 1))
        zero = full((1, 1, 1), 0.0, dtype="float16")
        clean = where(keep, reshape(hidden, (1, self.capacity, self.width)), zero)
        pooled = mul(matmul(pooling_weights, clean), self.root_hidden)
        if self.standardize:
            pooled = mul(sub(pooled, self.std_bias.value()), self.std_scale.value())
        return self.embedding_projection(self.pre_proj_norm(pooled, self.ones.value()))


class Gemma4UnifiedVisionStage(nn.Model):
    """Single-stage dynamic embedder for gemma4_12b unified vision."""

    def __init__(self, config: Gemma4DynamicVisionConfig, window: int, bits: int | None) -> None:
        self.window = window
        self.width = config.mm_embed_dim
        self.out_hidden_size = config.out_hidden_size
        self.posemb_size = config.mm_posemb_size
        self.patch_ln1 = nn.LayerNorm(config.patch_input_dim, eps=1e-5)
        self.patch_dense = _make_linear(config.patch_input_dim, self.width, bias=True, bits=bits)
        self.patch_ln2 = nn.LayerNorm(self.width, eps=1e-5)
        self.x_emb = nn.Embedding(self.posemb_size, self.width)
        self.y_emb = nn.Embedding(self.posemb_size, self.width)
        self.pos_norm = nn.LayerNorm(self.width, eps=1e-5)
        self.pre_proj_norm = RMSNorm(self.width, eps=config.rms_norm_eps)
        self.ones = DerivedConstant(
            f"gemma4.unified_ones.{self.width}",
            (self.width,),
            "float16",
            _OnesTable(self.width, self.width),
        )
        self.embedding_projection = _make_linear(self.width, config.out_hidden_size, bias=False, bits=bits)

        p = "model.vision_embedder"
        self.set_checkpoint_bindings(
            {
                "patch_ln1.weight": CheckpointBinding(f"{p}.patch_ln1.weight", absolute=True),
                "patch_ln1.bias": CheckpointBinding(f"{p}.patch_ln1.bias", absolute=True),
                "patch_dense.weight": CheckpointBinding(f"{p}.patch_dense.weight", absolute=True),
                "patch_dense.bias": CheckpointBinding(f"{p}.patch_dense.bias", absolute=True),
                "patch_ln2.weight": CheckpointBinding(f"{p}.patch_ln2.weight", absolute=True),
                "patch_ln2.bias": CheckpointBinding(f"{p}.patch_ln2.bias", absolute=True),
                "x_emb.weight": CheckpointBinding(
                    f"{p}.pos_embedding",
                    (
                        TensorTransform.narrow(axis=1, start=0, length=1),
                        TensorTransform("reshape", (self.posemb_size, self.width)),
                    ),
                    absolute=True,
                ),
                "y_emb.weight": CheckpointBinding(
                    f"{p}.pos_embedding",
                    (
                        TensorTransform.narrow(axis=1, start=1, length=1),
                        TensorTransform("reshape", (self.posemb_size, self.width)),
                    ),
                    absolute=True,
                ),
                "pos_norm.weight": CheckpointBinding(f"{p}.pos_norm.weight", absolute=True),
                "pos_norm.bias": CheckpointBinding(f"{p}.pos_norm.bias", absolute=True),
                "embedding_projection.weight": CheckpointBinding(
                    "model.embed_vision.embedding_projection.weight", absolute=True
                ),
            }
        )

    def forward(self, pixel_values: Tensor, pos_x: Tensor, pos_y: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.window, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        pixels = where(keep, pixel_values, zero)
        h = self.patch_ln2(self.patch_dense(self.patch_ln1(pixels)))
        pos = mul(add(self.x_emb(pos_x), self.y_emb(pos_y)), reshape(valid, (self.window, 1)))
        out = self.embedding_projection(self.pre_proj_norm(self.pos_norm(add(h, pos)), self.ones.value()))
        return reshape(where(keep, out, zero), (1, self.window, self.out_hidden_size))


def build_gemma4_dynamic_vision_encoder(
    config: Gemma4DynamicVisionConfig,
    *,
    window: int | None = None,
    bits: int = 8,
    kv_precision: str = "float16",
    name: str = "vision_encoder_dynamic",
) -> ComponentGraph:
    """Build a single-bucket dynamic Gemma4 vision ComponentGraph (encoder or unified)."""
    capacity = int(config.patch_capacity)
    if config.architecture == "unified":
        win = capacity if window is None else int(window)
        if type(win) is not int or win <= 0 or win % 32:
            raise ValueError("Gemma4 unified vision window must be a positive multiple of 32")
        if capacity <= 0 or capacity % win:
            raise ValueError("Gemma4 unified capacity must be a positive multiple of window")
        inputs = {
            "pixel_values": tir.TensorSpec((capacity, config.patch_input_dim)),
            "pos_x": tir.TensorSpec((capacity,), "int32"),
            "pos_y": tir.TensorSpec((capacity,), "int32"),
            "valid_patch_mask": tir.TensorSpec((capacity,)),
            "active_patches": tir.TensorSpec((1,), "int32"),
        }
        outputs = {"image_embeds": tir.TensorSpec((1, capacity, config.out_hidden_size))}
        bindings = GraphBuilder(bits)
        graph = tir.GraphBuilder(inputs)
        stage = bindings.stage(Gemma4UnifiedVisionStage(config, win, bits))
        result = graph.buffer(outputs["image_embeds"], name="image_embeds")
        with graph.loop(1) as layer:
            with graph.loop(graph.input("active_patches"), capacity=capacity // win, tile=win) as index:
                graph.call(
                    stage,
                    graph.view(graph.input("pixel_values"), (win, config.patch_input_dim), axis=0, index=index),
                    graph.view(graph.input("pos_x"), (win,), axis=0, index=index),
                    graph.view(graph.input("pos_y"), (win,), axis=0, index=index),
                    graph.view(graph.input("valid_patch_mask"), (win,), axis=0, index=index),
                    outputs=(graph.view(result, (1, win, config.out_hidden_size), axis=1, index=index),),
                    layer=layer,
                )
        return bindings.finish(name, "vision_encoder", graph.build({"image_embeds": result}), inputs, outputs)

    win = (256 if capacity % 256 == 0 else capacity) if window is None else int(window)
    if type(win) is not int or win <= 0 or win % 32:
        raise ValueError("Gemma4 encoder vision window must be a positive multiple of 32")
    if capacity <= 0 or capacity % win:
        raise ValueError("Gemma4 encoder capacity must be a positive multiple of window")
    width, heads, dim = config.hidden_size, config.num_heads, config.aligned_head_dim
    inputs = {
        "pixel_values": tir.TensorSpec((capacity, config.patch_input_dim)),
        "pos_x": tir.TensorSpec((capacity,), "int32"),
        "pos_y": tir.TensorSpec((capacity,), "int32"),
        "valid_patch_mask": tir.TensorSpec((capacity,)),
        "rope_cos": tir.TensorSpec((1, 1, capacity, dim)),
        "rope_sin": tir.TensorSpec((1, 1, capacity, dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, capacity)),
        "pooling_weights": tir.TensorSpec((1, config.output_capacity, capacity)),
        "active_patches": tir.TensorSpec((1,), "int32"),
    }
    outputs = {"image_embeds": tir.TensorSpec((1, config.output_capacity, config.out_hidden_size))}

    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs, input_layouts={"rope_cos": "4W32C", "rope_sin": "4W32C"})
    active = graph.input("active_patches")
    state = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_hidden")
    residual = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_residual")

    entry = bindings.stage(Gemma4VisionEntry(config, win, bits))
    with graph.loop(1) as layer:
        with graph.loop(active, capacity=capacity // win, tile=win) as index:
            graph.call(
                entry,
                graph.view(graph.input("pixel_values"), (win, config.patch_input_dim), axis=0, index=index),
                graph.view(graph.input("pos_x"), (win,), axis=0, index=index),
                graph.view(graph.input("pos_y"), (win,), axis=0, index=index),
                graph.view(graph.input("valid_patch_mask"), (win,), axis=0, index=index),
                outputs=(graph.view(state, (win, width), axis=0, index=index),),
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
    tiles, head_tile = preferred_static_attention_config(heads, dim, capacity=capacity)
    attention = replace(
        bindings.stage(StaticAttentionStage(tiles=tiles, head_tile=head_tile, prescaled=True)),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        projection = bindings.stage(
            Gemma4VisionProjection(config, win, bits, kv_precision),
            prefix="model.vision_tower.encoder.layers",
            indices=indices,
        )
        post = bindings.stage(
            Gemma4VisionPostAttention(config, win, bits),
            prefix="model.vision_tower.encoder.layers",
            indices=indices,
        )
        with graph.loop(active, capacity=capacity // win, tile=win) as index:
            graph.call(
                projection,
                graph.view(source, (win, width), axis=0, index=index),
                graph.view(graph.input("rope_cos"), (1, 1, win, dim), axis=2, index=index),
                graph.view(graph.input("rope_sin"), (1, 1, win, dim), axis=2, index=index),
                graph.view(graph.input("valid_patch_mask"), (win,), axis=0, index=index),
                outputs=tuple(graph.view(buf, (1, heads, win, dim), axis=2, index=index) for buf in qkv),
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
        with graph.loop(active, capacity=capacity // win, tile=win) as index:
            graph.call(
                post,
                graph.view(source, (win, width), axis=0, index=index),
                graph.view(context, (1, heads, win, dim), axis=2, index=index),
                graph.view(graph.input("valid_patch_mask"), (win,), axis=0, index=index),
                outputs=(graph.view(target, (win, width), axis=0, index=index),),
                layer=layer,
            )

    state = append_ping_pong_layers(graph, (0, config.num_hidden_layers), state, residual, emit_layer)

    pool_stage = bindings.stage(Gemma4VisionPoolHead(config, capacity, bits))
    result = graph.buffer(outputs["image_embeds"], name="image_embeds")
    with graph.loop(1) as layer:
        graph.call(
            pool_stage,
            state,
            graph.input("pooling_weights"),
            graph.input("valid_patch_mask"),
            outputs=(graph.view(result, outputs["image_embeds"].shape),),
            layer=layer,
        )
    return bindings.finish(name, "vision_encoder", graph.build({"image_embeds": result}), inputs, outputs)


class Gemma4DynamicVisionPipeline(CraftExportPipeline):
    """Single-bucket dynamic Craft pipeline for Gemma 4 / Gemma 4-E vision encoders."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        max_soft_tokens: int = 140,
        window: int | None = None,
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        expected_num_layers: int | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.max_soft_tokens = int(max_soft_tokens)
        self.window = window
        self.bits = 4 if (not int8 and (quant_groups or {}).get("vision") == 4) else 8
        self.expected_num_layers = expected_num_layers

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "max_soft_tokens": self.max_soft_tokens,
            "window": self.window,
            "bits": self.bits,
            "expected_num_layers": self.expected_num_layers,
        }

    def config(self) -> Gemma4DynamicVisionConfig:
        cfg = Gemma4DynamicVisionConfig.from_model_dir(self.model_dir, max_soft_tokens=self.max_soft_tokens)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(
                f"vision checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}"
            )
        return cfg

    def build_graphs(self) -> list[CraftGraphSpec]:
        cfg = self.config()
        built = build_gemma4_dynamic_vision_encoder(
            cfg,
            window=self.window,
            bits=self.bits,
            kv_precision="hmfp8",
            name=format_graph_name(self.model_name, "vision_encoder", "dynamic"),
        )
        return [
            CraftGraphSpec(
                component="vision_encoder",
                bucket="dynamic",
                name=built.name,
                weight_group="vision_encoder",
                program=built.program,
                registry=built.registry,
                compile_options=default_cpp_v2_build_options(),
            )
        ]

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return {}


def export_gemma4_vision_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    max_soft_tokens: int = 140,
    window: int | None = None,
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    expected_num_layers: int | None = None,
    debug_dir: str | None = None,
):
    """Build and materialize the single-bucket dynamic Gemma4 vision CraftBundle."""
    pipeline = Gemma4DynamicVisionPipeline(
        model_dir=model_dir,
        model_name=model_name,
        max_soft_tokens=max_soft_tokens,
        window=window,
        int8=int8,
        quant_groups=quant_groups,
        expected_num_layers=expected_num_layers,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
