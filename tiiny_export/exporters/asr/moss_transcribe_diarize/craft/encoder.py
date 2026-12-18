"""Craft Whisper-Medium + VQAdaptor audio encoder for MOSS-Transcribe-Diarize."""

from __future__ import annotations

import math
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    FlashAttention,
    QuantizationPolicy,
    Slice,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    component,
    gelu,
    nn,
    reshape,
    silu,
    transpose,
)
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    GraphBuilder,
    default_cpp_v2_build_options,
)

from .config import MossAudioCraftConfig


def _linear_kw(in_features: int, bits: int, act_bits: int = 8) -> dict[str, Any]:
    if bits < 16 and in_features % 64 == 0:
        return {
            "precision": QuantizationPolicy(
                weights=WeightQuantization(bits),
                activations=ActivationQuantization(bits=act_bits),
            )
        }
    return {"precision": None}


class MossEncoderConvPos(nn.Model):
    def __init__(self, cfg: MossAudioCraftConfig, *, positions: int) -> None:
        self.num_mel_bins = int(cfg.num_mel_bins)
        self.positions = int(positions)
        self.mel_frames = self.positions * 2
        self.d_model = cfg.d_model
        self.max_pos = cfg.max_source_positions
        self.conv1 = nn.Conv2d(
            self.num_mel_bins, self.d_model, (1, 3), stride=(1, 1), padding=(0, 1), bias=True, precision=None
        )
        self.conv2 = nn.Conv2d(
            self.d_model, self.d_model, (1, 3), stride=(1, 2), padding=(0, 1), bias=True, precision=None
        )
        if self.positions > self.max_pos:
            transforms = (TensorTransform.pad(axis=0, before=0, after=self.positions - self.max_pos),)
            param_rows = self.positions
            self._attr = f"pos_embed_{self.positions}"
        else:
            transforms = ()
            param_rows = self.max_pos
            self._attr = "pos_embed"
        setattr(
            self,
            self._attr,
            nn.Parameter(
                (param_rows, cfg.d_model),
                binding=CheckpointBinding(
                    "model.whisper_encoder.embed_positions.weight",
                    transforms,
                    absolute=True,
                ),
            ),
        )
        self.slice_pos = Slice(0, 0, self.positions) if self.positions < self.max_pos else None
        self.set_checkpoint_bindings(
            {
                "conv1.weight": CheckpointBinding(
                    "model.whisper_encoder.conv1.weight",
                    (TensorTransform("reshape", (self.d_model, self.num_mel_bins, 1, 3)),),
                    absolute=True,
                ),
                "conv1.bias": CheckpointBinding("model.whisper_encoder.conv1.bias", absolute=True),
                "conv2.weight": CheckpointBinding(
                    "model.whisper_encoder.conv2.weight",
                    (TensorTransform("reshape", (self.d_model, self.d_model, 1, 3)),),
                    absolute=True,
                ),
                "conv2.bias": CheckpointBinding("model.whisper_encoder.conv2.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, input_features: Tensor) -> Tensor:
        x = reshape(input_features, (1, self.num_mel_bins, 1, self.mel_frames))
        x = gelu(self.conv1(x), approximate=False)
        x = gelu(self.conv2(x), approximate=False)
        x = transpose(reshape(x, (1, self.d_model, self.positions)), (0, 2, 1))
        pos = getattr(self, self._attr).value()
        if self.slice_pos is not None:
            pos = self.slice_pos(pos)
        return add(x, reshape(pos, (1, self.positions, self.d_model)))


class MossEncoderLayer(nn.Model):
    def __init__(
        self,
        cfg: MossAudioCraftConfig,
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
        self.fc1 = nn.Linear(
            cfg.d_model, cfg.encoder_ffn_dim, bias=True, **_linear_kw(cfg.d_model, ffn_bits, act_bits)
        )
        self.fc2 = nn.Linear(
            cfg.encoder_ffn_dim, cfg.d_model, bias=True, **_linear_kw(cfg.encoder_ffn_dim, ffn_bits, act_bits)
        )

        p = f"model.whisper_encoder.layers.{layer_idx}"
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


class MossEncoderTail(nn.Model):
    def __init__(self, cfg: MossAudioCraftConfig, *, positions: int, bits: int, act_bits: int = 8) -> None:
        self.positions = int(positions)
        self.merge = cfg.audio_merge_size
        self.d_model = cfg.d_model
        self.layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        in_dim = cfg.d_model * cfg.audio_merge_size
        self.adapt0 = nn.Linear(in_dim, cfg.llm_hidden_size, bias=True, **_linear_kw(in_dim, bits, act_bits))
        self.adapt2 = nn.Linear(
            cfg.llm_hidden_size, cfg.llm_hidden_size, bias=True, **_linear_kw(cfg.llm_hidden_size, bits, act_bits)
        )
        self.adapt3 = nn.LayerNorm(
            cfg.llm_hidden_size, eps=cfg.adaptor_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.set_checkpoint_bindings(
            {
                "layer_norm.weight": CheckpointBinding("model.whisper_encoder.layer_norm.weight", absolute=True),
                "layer_norm.bias": CheckpointBinding("model.whisper_encoder.layer_norm.bias", absolute=True),
                "adapt0.weight": CheckpointBinding("model.vq_adaptor.layers.0.weight", absolute=True),
                "adapt0.bias": CheckpointBinding("model.vq_adaptor.layers.0.bias", absolute=True),
                "adapt2.weight": CheckpointBinding("model.vq_adaptor.layers.2.weight", absolute=True),
                "adapt2.bias": CheckpointBinding("model.vq_adaptor.layers.2.bias", absolute=True),
                "adapt3.weight": CheckpointBinding("model.vq_adaptor.layers.3.weight", absolute=True),
                "adapt3.bias": CheckpointBinding("model.vq_adaptor.layers.3.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        x = self.layer_norm(hidden)
        x = reshape(x, (1, self.positions // self.merge, self.d_model * self.merge))
        x = silu(self.adapt0(x))
        x = self.adapt2(x)
        return self.adapt3(x)


def build_moss_encoder_spec(
    cfg: MossAudioCraftConfig,
    *,
    positions: int,
    graph_name: str,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    inputs = {
        "input_features": tir.TensorSpec((1, cfg.num_mel_bins, positions * 2)),
        "attention_mask": tir.TensorSpec((1, 1, 1, positions)),
    }
    outputs = {
        "audio_embeds": tir.TensorSpec((1, positions // cfg.audio_merge_size, cfg.llm_hidden_size)),
    }
    builder = GraphBuilder(8)
    graph = tir.GraphBuilder(inputs)
    hidden, attn_mask = graph.inputs
    hidden = graph.call(builder.stage(MossEncoderConvPos(cfg, positions=positions), prefix="conv_pos"), hidden)
    for idx in range(cfg.encoder_layers):
        hidden = graph.call(
            builder.stage(
                MossEncoderLayer(
                    cfg,
                    layer_idx=idx,
                    positions=positions,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    act_bits=act_bits,
                ),
                prefix=f"layers.{idx}",
            ),
            hidden,
            attn_mask,
        )
    out = graph.call(
        builder.stage(MossEncoderTail(cfg, positions=positions, bits=head_bits, act_bits=act_bits), prefix="tail"),
        hidden,
    )
    built = builder.finish(graph_name, "encoder", graph.build({"audio_embeds": out}), inputs, outputs)
    return CraftGraphSpec(
        component="encoder_transformer",
        bucket=positions,
        name=built.name,
        weight_group="encoder",
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=2),
        inputs=built.inputs,
        outputs=built.outputs,
    )
