"""Craft encoder graph for Whisper-large-v3-turbo (32 encoder layers + 4 cross-KV projections)."""

from __future__ import annotations

import math
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    QuantizationPolicy,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    component,
    gelu,
    nn,
    reshape,
    transpose,
)
from tiiny_craft.nn import FlashAttention
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.common.craft.pipeline import CraftGraphSpec, default_cpp_v2_build_options

from .config import WhisperCraftConfig


def _linear_kw(in_features: int, bits: int, act_bits: int = 8) -> dict[str, Any]:
    if bits < 16 and in_features % 64 == 0:
        return {
            "precision": QuantizationPolicy(
                weights=WeightQuantization(bits),
                activations=ActivationQuantization(bits=act_bits),
            )
        }
    return {"precision": None}


class WhisperEncoderConvPos(nn.Model):
    def __init__(self, cfg: WhisperCraftConfig, *, positions: int) -> None:
        self.num_mel_bins = int(cfg.num_mel_bins)
        self.positions = int(positions)
        self.mel_frames = self.positions * 2
        self.d_model = cfg.d_model
        self.conv1 = nn.Conv2d(
            self.num_mel_bins, self.d_model, (1, 3), stride=(1, 1), padding=(0, 1), bias=True, precision=None
        )
        self.conv2 = nn.Conv2d(
            self.d_model, self.d_model, (1, 3), stride=(1, 2), padding=(0, 1), bias=True, precision=None
        )
        pad_after = max(0, self.positions - cfg.max_source_positions)
        transforms = (TensorTransform.pad(axis=0, before=0, after=pad_after),) if pad_after > 0 else ()
        self.pos_embed = nn.Parameter(
            (self.positions, cfg.d_model),
            binding=CheckpointBinding("model.encoder.embed_positions.weight", transforms, absolute=True),
        )
        self.set_checkpoint_bindings(
            {
                "conv1.weight": CheckpointBinding(
                    "model.encoder.conv1.weight",
                    (TensorTransform("reshape", (self.d_model, self.num_mel_bins, 1, 3)),),
                    absolute=True,
                ),
                "conv1.bias": CheckpointBinding("model.encoder.conv1.bias", absolute=True),
                "conv2.weight": CheckpointBinding(
                    "model.encoder.conv2.weight",
                    (TensorTransform("reshape", (self.d_model, self.d_model, 1, 3)),),
                    absolute=True,
                ),
                "conv2.bias": CheckpointBinding("model.encoder.conv2.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, input_features: Tensor) -> Tensor:
        x = reshape(input_features, (1, self.num_mel_bins, 1, self.mel_frames))
        x = gelu(self.conv1(x), approximate=False)
        x = gelu(self.conv2(x), approximate=False)
        x = transpose(reshape(x, (1, self.d_model, self.positions)), (0, 2, 1))
        return add(x, reshape(self.pos_embed.value(), (1, self.positions, self.d_model)))


class WhisperEncoderLayer(nn.Model):
    def __init__(
        self,
        cfg: WhisperCraftConfig,
        *,
        layer_idx: int,
        positions: int,
        attention_bits: int,
        ffn_bits: int,
        act_bits: int = 8,
    ) -> None:
        self.positions = int(positions)
        self.d_model = cfg.d_model
        self.heads = cfg.encoder_attention_heads
        self.head_dim = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.self_attn_layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        attn_kw = _linear_kw(cfg.d_model, attention_bits, act_bits)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False, **attn_kw)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)
        self.attn = FlashAttention(
            num_heads=self.heads,
            num_kv_heads=self.heads,
            scale=self.scale,
            is_causal=False,
            q_bits=attention_bits,
            k_bits=attention_bits,
            v_bits=attention_bits,
            p_bits=attention_bits,
        )
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)

        self.final_layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.fc1 = nn.Linear(cfg.d_model, cfg.encoder_ffn_dim, bias=True, **_linear_kw(cfg.d_model, ffn_bits, act_bits))
        self.fc2 = nn.Linear(
            cfg.encoder_ffn_dim, cfg.d_model, bias=True, **_linear_kw(cfg.encoder_ffn_dim, ffn_bits, act_bits)
        )

        p = f"model.encoder.layers.{layer_idx}"
        self.set_checkpoint_bindings(
            {
                "self_attn_layer_norm.weight": CheckpointBinding(f"{p}.self_attn_layer_norm.weight", absolute=True),
                "self_attn_layer_norm.bias": CheckpointBinding(f"{p}.self_attn_layer_norm.bias", absolute=True),
                "q_proj.weight": CheckpointBinding(f"{p}.self_attn.q_proj.weight", absolute=True),
                "q_proj.bias": CheckpointBinding(f"{p}.self_attn.q_proj.bias", absolute=True),
                "k_proj.weight": CheckpointBinding(f"{p}.self_attn.k_proj.weight", absolute=True),
                "v_proj.weight": CheckpointBinding(f"{p}.self_attn.v_proj.weight", absolute=True),
                "v_proj.bias": CheckpointBinding(f"{p}.self_attn.v_proj.bias", absolute=True),
                "out_proj.weight": CheckpointBinding(f"{p}.self_attn.out_proj.weight", absolute=True),
                "out_proj.bias": CheckpointBinding(f"{p}.self_attn.out_proj.bias", absolute=True),
                "final_layer_norm.weight": CheckpointBinding(f"{p}.final_layer_norm.weight", absolute=True),
                "final_layer_norm.bias": CheckpointBinding(f"{p}.final_layer_norm.bias", absolute=True),
                "fc1.weight": CheckpointBinding(f"{p}.fc1.weight", absolute=True),
                "fc1.bias": CheckpointBinding(f"{p}.fc1.bias", absolute=True),
                "fc2.weight": CheckpointBinding(f"{p}.fc2.weight", absolute=True),
                "fc2.bias": CheckpointBinding(f"{p}.fc2.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor, attention_mask: Tensor) -> Tensor:
        normed = self.self_attn_layer_norm(hidden)
        q = transpose(reshape(self.q_proj(normed), (1, self.positions, self.heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(reshape(self.k_proj(normed), (1, self.positions, self.heads, self.head_dim)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(normed), (1, self.positions, self.heads, self.head_dim)), (0, 2, 1, 3))
        attn_h = self.attn(q, k, v, mask=attention_mask)
        attn = reshape(transpose(attn_h, (0, 2, 1, 3)), (1, self.positions, self.d_model))
        hidden = add(hidden, self.out_proj(attn))
        ffn = self.fc2(gelu(self.fc1(self.final_layer_norm(hidden)), approximate=False))
        return add(hidden, ffn)


class WhisperEncoderNorm(nn.Model):
    def __init__(self, cfg: WhisperCraftConfig) -> None:
        self.layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.set_checkpoint_bindings(
            {
                "layer_norm.weight": CheckpointBinding("model.encoder.layer_norm.weight", absolute=True),
                "layer_norm.bias": CheckpointBinding("model.encoder.layer_norm.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        return self.layer_norm(hidden)


class WhisperCrossKVProj(nn.Model):
    def __init__(
        self,
        cfg: WhisperCraftConfig,
        *,
        decoder_layer_idx: int,
        positions: int,
        bits: int,
        act_bits: int = 8,
    ) -> None:
        self.positions = int(positions)
        self.heads = cfg.decoder_attention_heads
        self.head_dim = cfg.head_dim
        kw = _linear_kw(cfg.d_model, bits, act_bits)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False, **kw)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **kw)
        p = f"model.decoder.layers.{decoder_layer_idx}.encoder_attn"
        self.set_checkpoint_bindings(
            {
                "k_proj.weight": CheckpointBinding(f"{p}.k_proj.weight", absolute=True),
                "v_proj.weight": CheckpointBinding(f"{p}.v_proj.weight", absolute=True),
                "v_proj.bias": CheckpointBinding(f"{p}.v_proj.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, enc_hidden: Tensor) -> tuple[Tensor, Tensor]:
        k = transpose(reshape(self.k_proj(enc_hidden), (1, self.positions, self.heads, self.head_dim)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(enc_hidden), (1, self.positions, self.heads, self.head_dim)), (0, 2, 1, 3))
        return k, v


def build_whisper_encoder(
    cfg: WhisperCraftConfig,
    *,
    graph_name: str,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    act_bits: int = 8,
) -> ComponentGraph:
    pos = cfg.encoder_positions
    inputs = {
        "input_features": tir.TensorSpec((1, cfg.num_mel_bins, pos * 2)),
        "attention_mask": tir.TensorSpec((1, 1, 1, pos)),
    }
    outputs: dict[str, tir.TensorSpec] = {}
    for i in range(cfg.decoder_layers):
        outputs[f"cross_key_{i}"] = tir.TensorSpec((1, cfg.decoder_attention_heads, pos, cfg.head_dim))
    for i in range(cfg.decoder_layers):
        outputs[f"cross_value_{i}"] = tir.TensorSpec((1, cfg.decoder_attention_heads, pos, cfg.head_dim))

    builder = GraphBuilder(8)
    graph = tir.GraphBuilder(inputs)
    hidden, attn_mask = graph.inputs
    hidden = graph.call(builder.stage(WhisperEncoderConvPos(cfg, positions=pos), prefix="conv_pos"), hidden)

    for idx in range(cfg.encoder_layers):
        hidden = graph.call(
            builder.stage(
                WhisperEncoderLayer(
                    cfg,
                    layer_idx=idx,
                    positions=pos,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    act_bits=act_bits,
                ),
                prefix=f"layers.{idx}",
            ),
            hidden,
            attn_mask,
        )

    enc_out = graph.call(builder.stage(WhisperEncoderNorm(cfg), prefix="norm"), hidden)

    result_map: dict[str, Any] = {}
    cross_keys = []
    cross_vals = []
    for i in range(cfg.decoder_layers):
        ck, cv = graph.call(
            builder.stage(
                WhisperCrossKVProj(cfg, decoder_layer_idx=i, positions=pos, bits=attention_bits, act_bits=act_bits),
                prefix=f"cross_kv.layers.{i}",
            ),
            enc_out,
        )
        cross_keys.append(ck)
        cross_vals.append(cv)
    for i in range(cfg.decoder_layers):
        result_map[f"cross_key_{i}"] = cross_keys[i]
    for i in range(cfg.decoder_layers):
        result_map[f"cross_value_{i}"] = cross_vals[i]

    return builder.finish(graph_name, "encoder", graph.build(result_map), inputs, outputs)


def build_whisper_encoder_spec(
    cfg: WhisperCraftConfig,
    *,
    graph_name: str,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    built = build_whisper_encoder(
        cfg,
        graph_name=graph_name,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        act_bits=act_bits,
    )
    return CraftGraphSpec(
        component="encoder",
        bucket=cfg.encoder_positions,
        name=built.name,
        weight_group="encoder",
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=2),
        inputs=built.inputs,
        outputs=built.outputs,
    )
