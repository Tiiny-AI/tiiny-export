"""Shared dynamic single-bucket Craft ViT builder for MiniCPM-V 4.5 / 4.6 (SigLIP + Resampler/Merger)."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    FlashAttention,
    Tensor,
    TensorTransform,
    add,
    full,
    gelu,
    greater,
    matmul,
    mul,
    nn,
    reduce_sum,
    reshape,
    softmax,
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
    bias: bool = True,
    bits: Literal[4, 8] | None = None,
) -> nn.Linear:
    if bits is None or in_features % 64 != 0 or out_features % 64 != 0:
        return nn.Linear(in_features, out_features, bias=bias, precision=None)
    return nn.Linear(in_features, out_features, bias=bias, bits=bits)


@dataclass(frozen=True)
class SiglipDynamicVisionConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    patch_size: int
    image_size: int
    out_hidden_size: int
    head_mode: Literal["resampler", "merger_4x"]
    num_channels: int = 3
    layer_norm_eps: float = 1e-6
    hidden_act: str = "gelu_pytorch_tanh"
    query_num: int = 64
    resampler_num_heads: int | None = None
    vision_prefix: str = "vpm"
    resampler_prefix: str = "resampler"
    merger_prefix: str = "model.merger.mlp.0"

    @property
    def num_positions(self) -> int:
        side = self.image_size // self.patch_size
        return side * side

    @property
    def patch_input_dim(self) -> int:
        return self.num_channels * self.patch_size * self.patch_size

    @property
    def raw_head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def aligned_head_dim(self) -> int:
        return ((self.raw_head_dim + 63) // 64) * 64

    @property
    def aligned_attn_dim(self) -> int:
        return self.num_attention_heads * self.aligned_head_dim

    @property
    def aligned_intermediate_size(self) -> int:
        return ((self.intermediate_size + 63) // 64) * 64

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        *,
        head_mode: Literal["resampler", "merger_4x"],
        query_num: int = 64,
    ) -> SiglipDynamicVisionConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        vision = raw.get("vision_config")
        text = raw.get("text_config")
        hidden_size = text.get("hidden_size") if isinstance(text, dict) else raw.get("hidden_size")
        if not isinstance(vision, dict) or hidden_size is None:
            raise ValueError(f"{model_dir}: expected vision_config and hidden_size in config.json")
        default_vision_prefix = "vpm" if head_mode == "resampler" else "model.vision_tower"
        num_heads = int(vision["num_attention_heads"])
        return cls(
            hidden_size=int(vision["hidden_size"]),
            intermediate_size=int(vision["intermediate_size"]),
            num_attention_heads=num_heads,
            num_hidden_layers=int(vision["num_hidden_layers"]),
            patch_size=int(vision["patch_size"]),
            image_size=int(vision["image_size"]),
            out_hidden_size=int(hidden_size),
            head_mode=head_mode,
            num_channels=int(vision.get("num_channels", 3)),
            layer_norm_eps=float(vision.get("layer_norm_eps", 1e-6)),
            hidden_act=str(vision.get("hidden_act", "gelu_pytorch_tanh")),
            query_num=int(raw.get("query_num", query_num)),
            resampler_num_heads=int(hidden_size) // 128 if int(hidden_size) % 128 == 0 else num_heads,
            vision_prefix=default_vision_prefix,
        )


class SiglipVisionEntry(nn.Model):
    def __init__(self, config: SiglipDynamicVisionConfig, patches: int, bits: int | None) -> None:
        self.patches = patches
        self.patch_embedding = _make_linear(config.patch_input_dim, config.hidden_size, bias=True, bits=bits)
        self.position_embedding = nn.Embedding(config.num_positions, config.hidden_size)
        prefix = config.vision_prefix
        self.set_checkpoint_bindings(
            {
                "patch_embedding.weight": CheckpointBinding(
                    f"{prefix}.embeddings.patch_embedding.weight",
                    (TensorTransform("reshape", (config.hidden_size, config.patch_input_dim)),),
                    absolute=True,
                ),
                "patch_embedding.bias": CheckpointBinding(f"{prefix}.embeddings.patch_embedding.bias", absolute=True),
                "position_embedding.weight": CheckpointBinding(
                    f"{prefix}.embeddings.position_embedding.weight", absolute=True
                ),
            }
        )

    def forward(self, pixel_values: Tensor, position_ids: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.patches, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        pixels = where(keep, pixel_values, zero)
        emb = add(self.patch_embedding(pixels), self.position_embedding(position_ids))
        return where(keep, emb, zero)


class SiglipProjection(nn.Model):
    def __init__(
        self,
        config: SiglipDynamicVisionConfig,
        window: int,
        bits: int | None,
        kv_precision: str,
    ) -> None:
        self.window = window
        self.heads = config.num_attention_heads
        self.head_dim = config.aligned_head_dim
        self.scale = 1.0 / math.sqrt(config.raw_head_dim)
        self.kv_precision = kv_precision

        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        aligned_attn = config.aligned_attn_dim
        self.q_proj = _make_linear(config.hidden_size, aligned_attn, bias=True, bits=bits)
        self.k_proj = _make_linear(config.hidden_size, aligned_attn, bias=True, bits=bits)
        self.v_proj = _make_linear(config.hidden_size, aligned_attn, bias=True, bits=bits)

        pad_head = config.aligned_head_dim - config.raw_head_dim
        if pad_head > 0:
            raw_head = config.raw_head_dim
            out_w_transforms = (
                TensorTransform("reshape", (self.heads, raw_head, config.hidden_size)),
                TensorTransform.pad(axis=1, before=0, after=pad_head),
                TensorTransform("reshape", (aligned_attn, config.hidden_size)),
            )
            out_b_transforms = (
                TensorTransform("reshape", (self.heads, raw_head)),
                TensorTransform.pad(axis=1, before=0, after=pad_head),
                TensorTransform("reshape", (aligned_attn,)),
            )
            self.set_checkpoint_bindings(
                {
                    "q_proj.weight": CheckpointBinding("self_attn.q_proj.weight", out_w_transforms),
                    "q_proj.bias": CheckpointBinding("self_attn.q_proj.bias", out_b_transforms),
                    "k_proj.weight": CheckpointBinding("self_attn.k_proj.weight", out_w_transforms),
                    "k_proj.bias": CheckpointBinding("self_attn.k_proj.bias", out_b_transforms),
                    "v_proj.weight": CheckpointBinding("self_attn.v_proj.weight", out_w_transforms),
                    "v_proj.bias": CheckpointBinding("self_attn.v_proj.bias", out_b_transforms),
                }
            )
        else:
            self.set_checkpoint_bindings(
                {
                    "q_proj.weight": CheckpointBinding("self_attn.q_proj.weight"),
                    "q_proj.bias": CheckpointBinding("self_attn.q_proj.bias"),
                    "k_proj.weight": CheckpointBinding("self_attn.k_proj.weight"),
                    "k_proj.bias": CheckpointBinding("self_attn.k_proj.bias"),
                    "v_proj.weight": CheckpointBinding("self_attn.v_proj.weight"),
                    "v_proj.bias": CheckpointBinding("self_attn.v_proj.bias"),
                }
            )

    def forward(self, hidden: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        keep_4d = reshape(greater(valid, 0.0), (1, 1, self.window, 1))
        normed = self.layer_norm1(hidden)
        q = transpose(reshape(self.q_proj(normed), (1, self.window, self.heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(reshape(self.k_proj(normed), (1, self.window, self.heads, self.head_dim)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(normed), (1, self.window, self.heads, self.head_dim)), (0, 2, 1, 3))
        zero_4d = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep_4d, k, zero_4d), where(keep_4d, v, zero_4d), kv_precision=self.kv_precision)
        return mul(q, self.scale), k, v


class SiglipPostAttention(nn.Model):
    def __init__(
        self,
        config: SiglipDynamicVisionConfig,
        window: int,
        attention_bits: int | None,
        ffn_bits: int | None,
    ) -> None:
        self.window = window
        self.aligned_attn = config.aligned_attn_dim
        self.approximate = config.hidden_act == "gelu_pytorch_tanh"

        self.out_proj = _make_linear(self.aligned_attn, config.hidden_size, bias=True, bits=attention_bits)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.fc1 = _make_linear(config.hidden_size, config.aligned_intermediate_size, bias=True, bits=ffn_bits)
        self.fc2 = _make_linear(config.aligned_intermediate_size, config.hidden_size, bias=True, bits=ffn_bits)

        bindings: dict[str, CheckpointBinding] = {}
        pad_head = config.aligned_head_dim - config.raw_head_dim
        if pad_head > 0:
            bindings["out_proj.weight"] = CheckpointBinding(
                "self_attn.out_proj.weight",
                (
                    TensorTransform("reshape", (config.hidden_size, config.num_attention_heads, config.raw_head_dim)),
                    TensorTransform.pad(axis=2, before=0, after=pad_head),
                    TensorTransform("reshape", (config.hidden_size, self.aligned_attn)),
                ),
            )
        else:
            bindings["out_proj.weight"] = CheckpointBinding("self_attn.out_proj.weight")
        bindings["out_proj.bias"] = CheckpointBinding("self_attn.out_proj.bias")

        pad_inter = config.aligned_intermediate_size - config.intermediate_size
        if pad_inter > 0:
            bindings["fc1.weight"] = CheckpointBinding(
                "mlp.fc1.weight", (TensorTransform.pad(axis=0, before=0, after=pad_inter),)
            )
            bindings["fc1.bias"] = CheckpointBinding(
                "mlp.fc1.bias", (TensorTransform.pad(axis=0, before=0, after=pad_inter),)
            )
            bindings["fc2.weight"] = CheckpointBinding(
                "mlp.fc2.weight", (TensorTransform.pad(axis=1, before=0, after=pad_inter),)
            )
        else:
            bindings["fc1.weight"] = CheckpointBinding("mlp.fc1.weight")
            bindings["fc1.bias"] = CheckpointBinding("mlp.fc1.bias")
            bindings["fc2.weight"] = CheckpointBinding("mlp.fc2.weight")
        bindings["fc2.bias"] = CheckpointBinding("mlp.fc2.bias")
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, context: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.window, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        context = where(reshape(keep, (1, 1, self.window, 1)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        attn_out = self.out_proj(reshape(transpose(context, (0, 2, 1, 3)), (self.window, self.aligned_attn)))
        hidden = add(hidden, attn_out)
        mlp_out = self.fc2(gelu(self.fc1(self.layer_norm2(hidden)), approximate=self.approximate))
        return where(keep, add(hidden, mlp_out), zero)


class SiglipMerger4xHead(nn.Model):
    """MiniCPM-V 4.6 post-layernorm + 2x2 spatial merger MLP."""

    def __init__(self, config: SiglipDynamicVisionConfig, window: int, bits: int | None) -> None:
        self.merged_tokens = window // 4
        self.merged_dim = config.hidden_size * 4
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.pre_norm = nn.LayerNorm(self.merged_dim, eps=config.layer_norm_eps)
        self.linear_1 = _make_linear(self.merged_dim, self.merged_dim, bias=True, bits=bits)
        self.linear_2 = _make_linear(self.merged_dim, config.out_hidden_size, bias=True, bits=bits)
        vp, mp = config.vision_prefix, config.merger_prefix
        self.set_checkpoint_bindings(
            {
                "post_layernorm.weight": CheckpointBinding(f"{vp}.post_layernorm.weight", absolute=True),
                "post_layernorm.bias": CheckpointBinding(f"{vp}.post_layernorm.bias", absolute=True),
                "pre_norm.weight": CheckpointBinding(f"{mp}.pre_norm.weight", absolute=True),
                "pre_norm.bias": CheckpointBinding(f"{mp}.pre_norm.bias", absolute=True),
                "linear_1.weight": CheckpointBinding(f"{mp}.linear_1.weight", absolute=True),
                "linear_1.bias": CheckpointBinding(f"{mp}.linear_1.bias", absolute=True),
                "linear_2.weight": CheckpointBinding(f"{mp}.linear_2.weight", absolute=True),
                "linear_2.bias": CheckpointBinding(f"{mp}.linear_2.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, valid: Tensor) -> Tensor:
        keep = greater(reduce_sum(reshape(valid, (self.merged_tokens, 4)), dim=1, keepdim=True), 0.0)
        normed = reshape(self.post_layernorm(hidden), (self.merged_tokens, self.merged_dim))
        out = self.linear_2(gelu(self.linear_1(self.pre_norm(normed)), approximate=False))
        return where(keep, out, full((1, 1), 0.0, dtype="float16"))


class SiglipResamplerKVPrep(nn.Model):
    """Windowed post_layernorm + kv_proj + ln_kv for MiniCPM-V 4.5 Resampler."""

    def __init__(self, config: SiglipDynamicVisionConfig, window: int, bits: int | None) -> None:
        self.window = window
        self.embed_dim = config.out_hidden_size
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.kv_proj = _make_linear(config.hidden_size, self.embed_dim, bias=False, bits=bits)
        self.ln_kv = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        vp, rp = config.vision_prefix, config.resampler_prefix
        self.set_checkpoint_bindings(
            {
                "post_layernorm.weight": CheckpointBinding(f"{vp}.post_layernorm.weight", absolute=True),
                "post_layernorm.bias": CheckpointBinding(f"{vp}.post_layernorm.bias", absolute=True),
                "kv_proj.weight": CheckpointBinding(f"{rp}.kv_proj.weight", absolute=True),
                "ln_kv.weight": CheckpointBinding(f"{rp}.ln_kv.weight", absolute=True),
                "ln_kv.bias": CheckpointBinding(f"{rp}.ln_kv.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.window, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        x = self.ln_kv(self.kv_proj(self.post_layernorm(where(keep, hidden, zero))))
        return where(keep, x, zero)


class SiglipResamplerCrossAttn(nn.Model):
    """Dynamic-masked Perceiver Resampler mapping variable active patches into fixed ``query_num`` tokens."""

    def __init__(self, config: SiglipDynamicVisionConfig, capacity: int, bits: int | None) -> None:
        self.capacity = capacity
        self.query_num = config.query_num
        self.embed_dim = config.out_hidden_size
        self.num_heads = config.resampler_num_heads or max(1, self.embed_dim // 128)
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5

        self.query = nn.Parameter((self.query_num, self.embed_dim))
        self.ln_q = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.q_proj = _make_linear(self.embed_dim, self.embed_dim, bias=True, bits=bits)
        self.k_proj = _make_linear(self.embed_dim, self.embed_dim, bias=True, bits=bits)
        self.v_proj = _make_linear(self.embed_dim, self.embed_dim, bias=True, bits=bits)
        self.out_proj = _make_linear(self.embed_dim, self.embed_dim, bias=True, bits=bits)
        self.ln_post = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_eps)
        self.proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False, precision=None)

        rp = config.resampler_prefix
        e = self.embed_dim
        self.set_checkpoint_bindings(
            {
                "query": CheckpointBinding(f"{rp}.query", absolute=True),
                "ln_q.weight": CheckpointBinding(f"{rp}.ln_q.weight", absolute=True),
                "ln_q.bias": CheckpointBinding(f"{rp}.ln_q.bias", absolute=True),
                "q_proj.weight": CheckpointBinding(
                    f"{rp}.attn.in_proj_weight", (TensorTransform.narrow(axis=0, start=0, length=e),), absolute=True
                ),
                "q_proj.bias": CheckpointBinding(
                    f"{rp}.attn.in_proj_bias", (TensorTransform.narrow(axis=0, start=0, length=e),), absolute=True
                ),
                "k_proj.weight": CheckpointBinding(
                    f"{rp}.attn.in_proj_weight", (TensorTransform.narrow(axis=0, start=e, length=e),), absolute=True
                ),
                "k_proj.bias": CheckpointBinding(
                    f"{rp}.attn.in_proj_bias", (TensorTransform.narrow(axis=0, start=e, length=e),), absolute=True
                ),
                "v_proj.weight": CheckpointBinding(
                    f"{rp}.attn.in_proj_weight", (TensorTransform.narrow(axis=0, start=2 * e, length=e),), absolute=True
                ),
                "v_proj.bias": CheckpointBinding(
                    f"{rp}.attn.in_proj_bias", (TensorTransform.narrow(axis=0, start=2 * e, length=e),), absolute=True
                ),
                "out_proj.weight": CheckpointBinding(f"{rp}.attn.out_proj.weight", absolute=True),
                "out_proj.bias": CheckpointBinding(f"{rp}.attn.out_proj.bias", absolute=True),
                "ln_post.weight": CheckpointBinding(f"{rp}.ln_post.weight", absolute=True),
                "ln_post.bias": CheckpointBinding(f"{rp}.ln_post.bias", absolute=True),
                "proj.weight": CheckpointBinding(f"{rp}.proj", (TensorTransform.transpose(1, 0),), absolute=True),
            }
        )

    def forward(
        self, kv_features: Tensor, resampler_pos_embed: Tensor, attention_mask: Tensor, valid: Tensor
    ) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.capacity, 1))
        clean_kv = where(keep, kv_features, full((1, 1), 0.0, dtype="float16"))
        q_raw = add(self.query.value(), full((1, 1, 1), 0.0, dtype="float16"))
        q_in = self.ln_q(q_raw)
        k_in = add(clean_kv, resampler_pos_embed)
        v_in = clean_kv

        q = transpose(reshape(self.q_proj(q_in), (1, self.query_num, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(reshape(self.k_proj(k_in), (1, self.capacity, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(v_in), (1, self.capacity, self.num_heads, self.head_dim)), (0, 2, 1, 3))

        if self.capacity % 64 == 0 and self.head_dim % 32 == 0 and self.query_num % 32 == 0:
            ctx = FlashAttention(
                num_heads=self.num_heads,
                is_causal=False,
                scale=self.scale,
            )(q, k, v, mask=attention_mask)
        else:
            scores = add(matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2))), attention_mask)
            ctx = matmul(softmax(scores, dim=-1), v)
        out = self.out_proj(reshape(transpose(ctx, (0, 2, 1, 3)), (1, self.query_num, self.embed_dim)))
        return self.proj(self.ln_post(out))


def build_siglip_dynamic_vision_encoder(
    config: SiglipDynamicVisionConfig,
    *,
    patch_capacity: int = 1024,
    window: int | None = None,
    bits: int = 8,
    kv_precision: str = "float16",
    name: str = "vision_encoder_dynamic",
) -> ComponentGraph:
    """Build a single-bucket dynamic Craft ViT graph for MiniCPM-V 4.5 or 4.6."""
    capacity = int(patch_capacity)
    if window is None:
        window = 512 if capacity % 512 == 0 else (256 if capacity % 256 == 0 else capacity)
    if type(window) is not int or window <= 0 or window % 32:
        raise ValueError("SigLIP dynamic vision window must be a positive multiple of 32")
    if type(capacity) is not int or capacity <= 0 or capacity % window:
        raise ValueError("SigLIP vision capacity must be a positive multiple of the window")

    width, heads, dim = config.hidden_size, config.num_attention_heads, config.aligned_head_dim
    inputs: dict[str, tir.TensorSpec] = {
        "pixel_values": tir.TensorSpec((capacity, config.patch_input_dim)),
        "position_ids": tir.TensorSpec((capacity,), "int32"),
        "attention_mask": tir.TensorSpec((1, 1, 1, capacity)),
        "valid_patch_mask": tir.TensorSpec((capacity,)),
        "active_patches": tir.TensorSpec((1,), "int32"),
    }
    if config.head_mode == "resampler":
        inputs["resampler_pos_embed"] = tir.TensorSpec((capacity, config.out_hidden_size))
        outputs = {"image_embeds": tir.TensorSpec((1, config.query_num, config.out_hidden_size))}
    else:
        outputs = {"image_embeds": tir.TensorSpec((capacity // 4, config.out_hidden_size))}

    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    active = graph.input("active_patches")
    state = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_hidden")
    residual = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_residual")

    entry = bindings.stage(SiglipVisionEntry(config, window, bits))
    with graph.loop(1) as layer:
        with graph.loop(active, capacity=capacity // window, tile=window) as index:
            graph.call(
                entry,
                graph.view(graph.input("pixel_values"), (window, config.patch_input_dim), axis=0, index=index),
                graph.view(graph.input("position_ids"), (window,), axis=0, index=index),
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
    tiles, head_tile = preferred_static_attention_config(heads, dim, capacity=capacity)
    attention = replace(
        bindings.stage(StaticAttentionStage(tiles=tiles, head_tile=head_tile)),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        projection = bindings.stage(
            SiglipProjection(config, window, bits, kv_precision),
            prefix=f"{config.vision_prefix}.encoder.layers",
            indices=indices,
        )
        post = bindings.stage(
            SiglipPostAttention(config, window, bits, bits),
            prefix=f"{config.vision_prefix}.encoder.layers",
            indices=indices,
        )
        with graph.loop(active, capacity=capacity // window, tile=window) as index:
            graph.call(
                projection,
                graph.view(source, (window, width), axis=0, index=index),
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

    state = append_ping_pong_layers(graph, (0, config.num_hidden_layers), state, residual, emit_layer)

    result = graph.buffer(outputs["image_embeds"], name="image_embeds")
    if config.head_mode == "resampler":
        kv_features = graph.buffer(tir.TensorSpec((capacity, config.out_hidden_size)), name="resampler_kv")
        prep = bindings.stage(SiglipResamplerKVPrep(config, window, bits))
        with graph.loop(1) as layer:
            with graph.loop(active, capacity=capacity // window, tile=window) as index:
                graph.call(
                    prep,
                    graph.view(state, (window, width), axis=0, index=index),
                    graph.view(graph.input("valid_patch_mask"), (window,), axis=0, index=index),
                    outputs=(graph.view(kv_features, (window, config.out_hidden_size), axis=0, index=index),),
                    layer=layer,
                )
        resampler = bindings.stage(SiglipResamplerCrossAttn(config, capacity, bits))
        with graph.loop(1) as layer:
            graph.call(
                resampler,
                kv_features,
                graph.input("resampler_pos_embed"),
                graph.input("attention_mask"),
                graph.input("valid_patch_mask"),
                outputs=(graph.view(result, outputs["image_embeds"].shape),),
                layer=layer,
            )
    else:
        merger = bindings.stage(SiglipMerger4xHead(config, window, bits))
        with graph.loop(1) as layer:
            with graph.loop(active, capacity=capacity // window, tile=window) as index:
                graph.call(
                    merger,
                    graph.view(state, (window, width), axis=0, index=index),
                    graph.view(graph.input("valid_patch_mask"), (window,), axis=0, index=index),
                    outputs=(graph.view(result, (window // 4, config.out_hidden_size), axis=0, index=index),),
                    layer=layer,
                )

    return bindings.finish(
        name,
        "vision_encoder",
        graph.build({"image_embeds": result}),
        inputs,
        outputs,
    )


class SiglipDynamicVisionPipeline(CraftExportPipeline):
    """Single-bucket dynamic Craft pipeline for MiniCPM-V 4.5 / 4.6 vision encoders."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        head_mode: Literal["resampler", "merger_4x"],
        patch_capacity: int = 1024,
        window: int | None = None,
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        expected_num_layers: int | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.head_mode = head_mode
        self.patch_capacity = int(patch_capacity)
        self.window = window
        self.bits = 4 if (not int8 and (quant_groups or {}).get("vision") == 4) else 8
        self.expected_num_layers = expected_num_layers

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "head_mode": self.head_mode,
            "patch_capacity": self.patch_capacity,
            "window": self.window,
            "bits": self.bits,
            "expected_num_layers": self.expected_num_layers,
        }

    def config(self) -> SiglipDynamicVisionConfig:
        cfg = SiglipDynamicVisionConfig.from_model_dir(self.model_dir, head_mode=self.head_mode)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(
                f"vision checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}"
            )
        return cfg

    def build_graphs(self) -> list[CraftGraphSpec]:
        cfg = self.config()
        built = build_siglip_dynamic_vision_encoder(
            cfg,
            patch_capacity=self.patch_capacity,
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


def export_siglip_vision_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    head_mode: Literal["resampler", "merger_4x"],
    patch_capacity: int = 1024,
    window: int | None = None,
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    expected_num_layers: int | None = None,
    debug_dir: str | None = None,
):
    """Build and materialize the single-bucket dynamic SigLIP vision CraftBundle."""
    pipeline = SiglipDynamicVisionPipeline(
        model_dir=model_dir,
        model_name=model_name,
        head_mode=head_mode,
        patch_capacity=patch_capacity,
        window=window,
        int8=int8,
        quant_groups=quant_groups,
        expected_num_layers=expected_num_layers,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
