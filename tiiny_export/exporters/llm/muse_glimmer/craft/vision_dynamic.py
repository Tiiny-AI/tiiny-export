"""Muse Glimmer 1.5 dynamic single-bucket Craft ViT builder & input packer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import tiiny_ir as tir
import torch
import torch.nn.functional as F

from tiiny_craft import (
    CheckpointBinding,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    gelu,
    mul,
    nn,
    reduce_sum,
    reshape,
    transpose,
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
from .model import UnitNorm as UnscaledNorm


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
class MuseDynamicVisionConfig:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_heads: int = 16
    depth: int = 50
    in_channels: int = 3
    patch_temporal: int = 2
    patch_size: int = 14
    merge_size: int = 2
    pos_emb_height: int = 32
    pos_emb_width: int = 32
    projector_hidden_size: int = 4096
    projector_hidden_act: str = "gelu"
    text_hidden_size: int = 6656
    layer_norm_eps: float = 1e-5
    text_rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    hidden_act: str = "gelu"
    checkpoint_prefix: str = "model.vision_tower"

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> MuseDynamicVisionConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        vision = raw.get("vision_config")
        if not isinstance(vision, dict):
            raise ValueError(f"{model_dir}: missing vision_config in config.json")
        text = raw.get("text_config", {})
        rope = vision.get("rope_parameters") or {}
        return cls(
            hidden_size=int(vision.get("hidden_size", 1536)),
            intermediate_size=int(vision.get("intermediate_size", 8960)),
            num_heads=int(vision.get("num_attention_heads", 16)),
            depth=int(vision.get("num_hidden_layers", 50)),
            in_channels=3,
            patch_temporal=int(vision.get("patch_temporal", 2)),
            patch_size=int(vision.get("patch_size", 14)),
            merge_size=int(vision.get("merge_size", 2)),
            pos_emb_height=int(vision.get("pos_emb_height", 32)),
            pos_emb_width=int(vision.get("pos_emb_width", 32)),
            projector_hidden_size=int(raw.get("projector_hidden_size", 4096)),
            projector_hidden_act=str(raw.get("projector_hidden_act", "gelu")),
            text_hidden_size=int(text.get("hidden_size", 6656)),
            layer_norm_eps=float(vision.get("layer_norm_eps", 1e-5)),
            text_rms_norm_eps=float(text.get("rms_norm_eps", 1e-5)),
            rope_theta=float(rope.get("rope_theta", 10000.0)),
            hidden_act=str(vision.get("hidden_act", "gelu")),
        )

    @property
    def source_head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def padded_head_dim(self) -> int:
        return ((self.source_head_dim + 63) // 64) * 64

    @property
    def patch_input_dim(self) -> int:
        return self.patch_temporal * self.in_channels * self.patch_size * self.patch_size

    @property
    def num_position_embeddings(self) -> int:
        return self.pos_emb_height * self.pos_emb_width

    @property
    def merge_area(self) -> int:
        return self.merge_size * self.merge_size

    @property
    def merged_dim(self) -> int:
        return self.hidden_size * self.merge_area


def _get_pixel_shuffle_index(grid_thw: torch.Tensor, merge_size: int) -> torch.Tensor:
    indices = []
    offset = 0
    for frames, height, width in grid_thw.tolist():
        frames, height, width = int(frames), int(height), int(width)
        perm = torch.arange(height * width, device=grid_thw.device)
        perm = perm.view(height // merge_size, merge_size, width // merge_size, merge_size)
        perm = perm.permute(0, 2, 1, 3).reshape(-1)
        if frames > 1:
            f_off = (torch.arange(frames, device=grid_thw.device) * height * width).view(frames, 1)
            perm = (perm.unsqueeze(0) + f_off).reshape(-1)
        indices.append(perm + offset)
        offset += frames * height * width
    return torch.cat(indices, dim=0)


def build_muse_vision_inputs(
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor | Sequence[int],
    *,
    patch_capacity: int = 1024,
    num_grid_per_side: int = 32,
    head_dim: int = 96,
    aligned_head_dim: int = 128,
    merge_size: int = 2,
    rope_theta: float = 10000.0,
) -> tuple[dict[str, torch.Tensor], int]:
    """Pack a single image's patches into pre-shuffled Craft dynamic ViT inputs.

    Returns ``(inputs_dict, active_merged_tokens)``.
    """
    from transformers.vision_utils import (
        get_vision_interpolation_indices_and_weights,
        get_vision_position_ids,
    )

    if isinstance(grid_thw, torch.Tensor):
        g_thw = grid_thw.detach().cpu().long().view(1, 3)
    else:
        g_thw = torch.tensor([list(grid_thw)], dtype=torch.long)

    ft, gh, gw = (int(x) for x in g_thw[0].tolist())
    if gh % merge_size or gw % merge_size:
        raise ValueError(f"Logical grid {(gh, gw)} must be divisible by merge_size={merge_size}")
    active = ft * gh * gw
    if active > patch_capacity:
        raise ValueError(f"Active patches {active} exceed patch_capacity={patch_capacity}")

    # Match MuseGlimmerVisionPatchEmbedder exactly (meshgrid(h,w,indexing='xy') -> [0,2,1])
    interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
        g_thw[:, [0, 2, 1]],
        num_grid_per_side=num_grid_per_side,
        mode="bilinear",
        align_corners=False,
        spatial_merge_size=1,
        padding="zeros",
    )
    pos_ids = get_vision_position_ids(g_thw, spatial_merge_size=1).flip(-1) + 1
    shuffle_idx = _get_pixel_shuffle_index(g_thw, merge_size)

    pv_src = pixel_values.detach().cpu().float()[:active]
    pv_shuf = pv_src[shuffle_idx]
    idx_shuf = interp_indices[shuffle_idx].long()
    w_shuf = interp_weights[shuffle_idx].float()
    pos_shuf = pos_ids[shuffle_idx].float()  # [active, 2]

    # Axial 2D RoPE matching MuseGlimmerVisionRotaryEmbedding
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
    freqs = (pos_shuf[..., None] * inv_freq).flatten(1)  # [active, head_dim // 2]
    pad_half = (aligned_head_dim - head_dim) // 2
    if pad_half > 0:
        freqs = F.pad(freqs, (0, pad_half))
    angles = torch.cat((freqs, freqs), dim=-1)  # [active, aligned_head_dim]

    pv_out = torch.zeros((patch_capacity, pv_src.shape[-1]), dtype=torch.float16)
    pv_out[:active] = pv_shuf.to(torch.float16)

    pos_indices = torch.zeros((patch_capacity * 4,), dtype=torch.int32)
    pos_indices[: active * 4] = idx_shuf.reshape(-1).to(torch.int32)

    pos_weights = torch.zeros((patch_capacity * 4,), dtype=torch.float16)
    pos_weights[: active * 4] = w_shuf.reshape(-1).to(torch.float16)

    rope_cos = torch.zeros((1, 1, patch_capacity, aligned_head_dim), dtype=torch.float16)
    rope_sin = torch.zeros((1, 1, patch_capacity, aligned_head_dim), dtype=torch.float16)
    rope_cos[0, 0, :active] = angles.cos().to(torch.float16)
    rope_sin[0, 0, :active] = angles.sin().to(torch.float16)

    attention_mask = torch.full((1, 1, 1, patch_capacity), -65504.0, dtype=torch.float16)
    attention_mask[..., :active] = 0.0
    valid_patch_mask = torch.zeros((patch_capacity,), dtype=torch.float16)
    valid_patch_mask[:active] = 1.0
    active_patches = torch.tensor([active], dtype=torch.int32)

    return (
        {
            "pixel_values": pv_out,
            "pos_indices": pos_indices,
            "pos_weights": pos_weights,
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "attention_mask": attention_mask,
            "valid_patch_mask": valid_patch_mask,
            "active_patches": active_patches,
        },
        active // (merge_size * merge_size),
    )


class MuseVisionEntry(nn.Model):
    def __init__(self, config: MuseDynamicVisionConfig, window: int) -> None:
        self.window = window
        # 1176 is not divisible by 64, keep full FP16 precision
        self.patch_embed = nn.Linear(config.patch_input_dim, config.hidden_size, bias=False, precision=None)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        prefix = config.checkpoint_prefix
        self.set_checkpoint_bindings(
            {
                "patch_embed.weight": CheckpointBinding(f"{prefix}.patch_embedder.patch_embedding.weight", absolute=True),
                "pos_embed.weight": CheckpointBinding(
                    f"{prefix}.patch_embedder.position_embedding_table.weight", absolute=True
                ),
                "ln_pre.weight": CheckpointBinding(f"{prefix}.ln_pre.weight", absolute=True),
                "ln_pre.bias": CheckpointBinding(f"{prefix}.ln_pre.bias", absolute=True),
            }
        )

    def forward(self, pixels: Tensor, indices: Tensor, weights: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(valid, (self.window, 1))
        positions = reduce_sum(
            mul(self.pos_embed(reshape(indices, (self.window, 4))), reshape(weights, (self.window, 4, 1))),
            dim=1,
        )
        return mul(self.ln_pre(add(self.patch_embed(pixels), positions)), keep)


class MuseVisionQKV(nn.Module):
    def __init__(self, config: MuseDynamicVisionConfig, window: int, bits: int | None) -> None:
        self.window = window
        self.heads = config.num_heads
        self.head_dim = config.padded_head_dim
        source_head = config.source_head_dim
        half = source_head // 2
        pad_half = (self.head_dim - source_head) // 2
        inner = self.heads * self.head_dim

        self.q_proj = _make_linear(config.hidden_size, inner, bias=True, bits=bits)
        self.k_proj = _make_linear(config.hidden_size, inner, bias=True, bits=bits)
        self.v_proj = _make_linear(config.hidden_size, inner, bias=True, bits=bits)

        bindings: dict[str, CheckpointBinding] = {}
        for name in ("q_proj", "k_proj", "v_proj"):
            if pad_half > 0:
                bindings[f"{name}.weight"] = CheckpointBinding(
                    f"{name}.weight",
                    (
                        TensorTransform("reshape", (self.heads, 2, half, config.hidden_size)),
                        TensorTransform.pad(axis=2, before=0, after=pad_half),
                        TensorTransform("reshape", (inner, config.hidden_size)),
                    ),
                )
                bindings[f"{name}.bias"] = CheckpointBinding(
                    f"{name}.bias",
                    (
                        TensorTransform("reshape", (self.heads, 2, half)),
                        TensorTransform.pad(axis=2, before=0, after=pad_half),
                        TensorTransform("reshape", (inner,)),
                    ),
                )
            else:
                bindings[f"{name}.weight"] = CheckpointBinding(f"{name}.weight")
                bindings[f"{name}.bias"] = CheckpointBinding(f"{name}.bias")
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        query = reshape(self.q_proj(hidden), (1, self.window, self.heads, self.head_dim))
        key = reshape(self.k_proj(hidden), (1, self.window, self.heads, self.head_dim))
        value = transpose(reshape(self.v_proj(hidden), (1, self.window, self.heads, self.head_dim)), (0, 2, 1, 3))
        query = transpose(RoPE()(query, rope_cos, rope_sin), (0, 2, 1, 3))
        key = transpose(RoPE()(key, rope_cos, rope_sin), (0, 2, 1, 3))
        return query, key, value


class MuseVisionProjection(nn.Model):
    def __init__(
        self,
        config: MuseDynamicVisionConfig,
        window: int,
        bits: int | None,
        kv_precision: str,
    ) -> None:
        self.window = window
        self.kv_precision = kv_precision
        self.scale = config.source_head_dim**-0.5
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = MuseVisionQKV(config, window, bits)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, v = self.attn(self.norm1(hidden), transpose(cosine, (0, 2, 1, 3)), transpose(sine, (0, 2, 1, 3)))
        if self.kv_precision == "hmfp8":
            v = mul(v, reshape(valid, (1, 1, self.window, 1)))
        k, v = pack_kv_if_hmfp8(k, v, kv_precision=self.kv_precision)
        return mul(q, self.scale), k, v


class MuseVisionPostAttention(nn.Model):
    def __init__(
        self,
        config: MuseDynamicVisionConfig,
        window: int,
        attention_bits: int | None,
        ffn_bits: int | None,
    ) -> None:
        self.window = window
        self.heads = config.num_heads
        self.head_dim = config.padded_head_dim
        self.inner = self.heads * self.head_dim
        self.approximate = config.hidden_act == "gelu_pytorch_tanh"

        self.proj = _make_linear(self.inner, config.hidden_size, bias=True, bits=attention_bits)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.fc1 = _make_linear(config.hidden_size, config.intermediate_size, bias=True, bits=ffn_bits)
        self.fc2 = _make_linear(config.intermediate_size, config.hidden_size, bias=True, bits=ffn_bits)

        half = config.source_head_dim // 2
        pad_half = (self.head_dim - config.source_head_dim) // 2
        bindings: dict[str, CheckpointBinding] = {}
        if pad_half > 0:
            bindings["proj.weight"] = CheckpointBinding(
                "attn.proj.weight",
                (
                    TensorTransform("reshape", (config.hidden_size, self.heads, 2, half)),
                    TensorTransform.pad(axis=3, before=0, after=pad_half),
                    TensorTransform("reshape", (config.hidden_size, self.inner)),
                ),
            )
        else:
            bindings["proj.weight"] = CheckpointBinding("attn.proj.weight")
        bindings["proj.bias"] = CheckpointBinding("attn.proj.bias")
        bindings["fc1.weight"] = CheckpointBinding("mlp.fc1.weight")
        bindings["fc1.bias"] = CheckpointBinding("mlp.fc1.bias")
        bindings["fc2.weight"] = CheckpointBinding("mlp.fc2.weight")
        bindings["fc2.bias"] = CheckpointBinding("mlp.fc2.bias")
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, context: Tensor) -> Tensor:
        attn_out = self.proj(reshape(transpose(context, (0, 2, 1, 3)), (self.window, self.inner)))
        hidden = add(hidden, attn_out)
        mlp_out = self.fc2(gelu(self.fc1(self.norm2(hidden)), approximate=self.approximate))
        return add(hidden, mlp_out)


class MuseVisionHead(nn.Model):
    def __init__(self, config: MuseDynamicVisionConfig, window: int, bits: int | None) -> None:
        self.hidden_size = config.hidden_size
        self.merge_area = config.merge_area
        self.merged_tokens = window // config.merge_area
        self.merged_dim = config.merged_dim
        self.proj_approx = config.projector_hidden_act == "gelu_pytorch_tanh"

        self.ln_post = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.fc1 = _make_linear(self.merged_dim, config.projector_hidden_size, bias=False, bits=bits)
        self.fc2 = _make_linear(config.projector_hidden_size, config.projector_hidden_size, bias=False, bits=bits)
        self.vision_projection = _make_linear(config.projector_hidden_size, config.text_hidden_size, bias=False, bits=bits)
        self.perception_emb_norm = UnscaledNorm(config.text_hidden_size, config.text_rms_norm_eps)

        prefix = config.checkpoint_prefix
        self.set_checkpoint_bindings(
            {
                "ln_post.weight": CheckpointBinding(f"{prefix}.ln_post.weight", absolute=True),
                "ln_post.bias": CheckpointBinding(f"{prefix}.ln_post.bias", absolute=True),
                "fc1.weight": CheckpointBinding("model.vision_adapter.fc1.weight", absolute=True),
                "fc2.weight": CheckpointBinding("model.vision_adapter.fc2.weight", absolute=True),
                "vision_projection.weight": CheckpointBinding("model.vision_projection.weight", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        normed = self.ln_post(hidden)
        # Match MuseGlimmerVisionModel.pixel_shuffle: view(-1, 4, D).permute(0, 2, 1).reshape(-1, 4*D)
        x = reshape(
            transpose(reshape(normed, (self.merged_tokens, self.merge_area, self.hidden_size)), (0, 2, 1)),
            (self.merged_tokens, self.merged_dim),
        )
        x = gelu(self.fc1(x), approximate=self.proj_approx)
        x = gelu(self.fc2(x), approximate=self.proj_approx)
        x = self.vision_projection(x)
        return self.perception_emb_norm(x)


def build_muse_dynamic_vision_encoder(
    config: MuseDynamicVisionConfig,
    *,
    patch_capacity: int = 1024,
    window: int = 256,
    bits: int = 4,
    kv_precision: str = "hmfp8",
    name: str = "muse_glimmer_vision_encoder_dynamic",
) -> ComponentGraph:
    capacity = int(patch_capacity)
    win = int(window)
    if win <= 0 or win % 32 or win % config.merge_area:
        raise ValueError("vision window must be a positive multiple of 32 and merge_area")
    if capacity <= 0 or capacity % win:
        raise ValueError("vision capacity must be a positive multiple of the window")

    width, heads, dim = config.hidden_size, config.num_heads, config.padded_head_dim
    prefix = config.checkpoint_prefix

    inputs = {
        "pixel_values": tir.TensorSpec((capacity, config.patch_input_dim)),
        "pos_indices": tir.TensorSpec((capacity * 4,), "int32"),
        "pos_weights": tir.TensorSpec((capacity * 4,)),
        "rope_cos": tir.TensorSpec((1, 1, capacity, dim)),
        "rope_sin": tir.TensorSpec((1, 1, capacity, dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, capacity)),
        "valid_patch_mask": tir.TensorSpec((capacity,)),
        "active_patches": tir.TensorSpec((1,), "int32"),
    }
    outputs = {
        "image_embeds": tir.TensorSpec((capacity // config.merge_area, config.text_hidden_size)),
    }

    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs, input_layouts={"rope_cos": "4W32C", "rope_sin": "4W32C"})
    active = graph.input("active_patches")
    state = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_hidden")
    residual = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_residual")

    entry = bindings.stage(MuseVisionEntry(config, win))
    with graph.loop(1) as layer:
        with graph.loop(active, capacity=capacity // win, tile=win) as index:
            graph.call(
                entry,
                graph.view(graph.input("pixel_values"), (win, config.patch_input_dim), axis=0, index=index),
                graph.view(graph.input("pos_indices"), (win * 4,), axis=0, index=index),
                graph.view(graph.input("pos_weights"), (win * 4,), axis=0, index=index),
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
    attention = bindings.stage(StaticAttentionStage(tiles=tiles, head_tile=head_tile), native_io=True)

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        projection = bindings.stage(
            MuseVisionProjection(config, win, bits, kv_precision),
            prefix=f"{prefix}.layers",
            indices=indices,
        )
        post = bindings.stage(
            MuseVisionPostAttention(config, win, bits, bits),
            prefix=f"{prefix}.layers",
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
                outputs=(graph.view(target, (win, width), axis=0, index=index),),
                layer=layer,
            )

    state = append_ping_pong_layers(graph, (0, config.depth), state, residual, emit_layer)

    head = bindings.stage(MuseVisionHead(config, win, bits))
    result = graph.buffer(outputs["image_embeds"], name="image_embeds")
    with graph.loop(1) as layer:
        with graph.loop(active, capacity=capacity // win, tile=win) as index:
            graph.call(
                head,
                graph.view(state, (win, width), axis=0, index=index),
                outputs=(graph.view(result, (win // config.merge_area, config.text_hidden_size), axis=0, index=index),),
                layer=layer,
            )

    return bindings.finish(
        name,
        "vision_encoder",
        graph.build({"image_embeds": result}),
        inputs,
        outputs,
    )


class MuseDynamicVisionPipeline(CraftExportPipeline):
    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "muse_glimmer",
        patch_capacity: int = 1024,
        window: int = 256,
        bits: int = 4,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.patch_capacity = int(patch_capacity)
        self.window = int(window)
        self.bits = int(bits)

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "patch_capacity": self.patch_capacity,
            "window": self.window,
            "bits": self.bits,
        }

    def build_graphs(self) -> list[CraftGraphSpec]:
        cfg = MuseDynamicVisionConfig.from_model_dir(self.model_dir)
        built = build_muse_dynamic_vision_encoder(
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


def export_muse_vision_bundle(
    *,
    model_dir: str,
    model_name: str = "muse_glimmer",
    output_dir: str,
    cache_dir: str,
    patch_capacity: int = 1024,
    window: int = 256,
    bits: int = 4,
):
    """Compile and materialize Muse Glimmer 1.5 dynamic ViT + adapter into a CraftBundle."""
    pipeline = MuseDynamicVisionPipeline(
        model_dir=model_dir,
        model_name=model_name,
        patch_capacity=patch_capacity,
        window=window,
        bits=bits,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir)
