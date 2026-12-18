"""Craft builders for Nemotron-3.5-Transcribe audio encoders, fusion, and timestamp head."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    DerivedConstant,
    QuantizationPolicy,
    RoPE,
    ScaledDotProductAttention,
    Tensor,
    WeightQuantization,
    add,
    constant,
    gelu,
    mul,
    nn,
    reduce_mean,
    reshape,
    sub,
    transpose,
)
from tiiny_export.exporters.common.craft.pipeline import (
    CraftGraphSpec,
    default_cpp_v2_build_options,
    with_named_ports,
)
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers

from ..metadata import encoder_config
from .weights import NEMOTRON_SYNTH_PREFIX, padded_channel_indices


def _linear_kw(in_features: int, bits: int, act_bits: int = 8) -> dict[str, Any]:
    if bits < 16 and in_features % 64 == 0:
        return {
            "precision": QuantizationPolicy(
                weights=WeightQuantization(bits),
                activations=ActivationQuantization(bits=act_bits),
            )
        }
    return {"precision": None}


@dataclass(frozen=True)
class _AudioRopeTable:
    """Compute (1, 1, length, padded_dim) cos or sin RoPE table matching wrappers/rope.py."""

    length: int
    dim: int
    rotary_dim: int
    theta: float
    kind: str

    def build(self) -> np.ndarray:
        freqs = self.theta ** (-np.arange(0, self.rotary_dim, 2, dtype=np.float32) / self.rotary_dim)
        angles = np.arange(self.length, dtype=np.float32)[:, None] * freqs[None, :]
        half = self.dim // 2
        rhalf = self.rotary_dim // 2
        if self.kind == "cos":
            table = np.ones((self.length, half), dtype=np.float32)
            table[:, :rhalf] = np.cos(angles)
        else:
            table = np.zeros((self.length, half), dtype=np.float32)
            table[:, :rhalf] = np.sin(angles)
        full = np.concatenate((table, table), axis=-1)
        return full.reshape(1, 1, self.length, self.dim).astype(np.float16)


@dataclass(frozen=True)
class _PaddingMaskConstant:
    dim: int
    rotary_dim: int
    padded: int

    def build(self) -> np.ndarray:
        indices = padded_channel_indices(self.dim, self.rotary_dim, self.padded)
        return (indices < 0).astype(np.float16).reshape(1, 1, 1, self.padded)


class NemotronAudioPreEncode(nn.Model):
    def __init__(self, *, prefix: str, hidden_size: int, bits: int, act_bits: int = 8) -> None:
        self.hidden_size = int(hidden_size)
        self.proj = nn.Linear(1024, self.hidden_size, bias=False, **_linear_kw(1024, bits, act_bits))
        self.embed_norm = nn.LayerNorm(self.hidden_size, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
        self.set_checkpoint_bindings(
            {
                "proj.weight": CheckpointBinding(f"{prefix}.pre_encode.proj.weight", absolute=True),
                "embed_norm.weight": CheckpointBinding(f"{prefix}.embed_norm.weight", absolute=True),
                "embed_norm.bias": CheckpointBinding(f"{prefix}.embed_norm.bias", absolute=True),
            }
        )

    def forward(self, stacked_mel: Tensor) -> Tensor:
        return self.embed_norm(self.proj(stacked_mel))


class NemotronStreamingPreEncode(nn.Model):
    def __init__(self, *, prefix: str, hidden_size: int, bits: int, act_bits: int = 8) -> None:
        self.hidden_size = int(hidden_size)
        self.proj = nn.Linear(1024, self.hidden_size, bias=False, **_linear_kw(1024, bits, act_bits))
        self.embed_norm = nn.LayerNorm(self.hidden_size, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
        self.learned_silence = nn.Parameter(
            (self.hidden_size,),
            binding=CheckpointBinding(
                "perception.encoder.diarization_model.sortformer_modules.learnable_sil_emb",
                absolute=True,
            ),
        )
        self.set_checkpoint_bindings(
            {
                "proj.weight": CheckpointBinding(f"{prefix}.pre_encode.proj.weight", absolute=True),
                "embed_norm.weight": CheckpointBinding(f"{prefix}.embed_norm.weight", absolute=True),
                "embed_norm.bias": CheckpointBinding(f"{prefix}.embed_norm.bias", absolute=True),
            }
        )

    def forward(self, stacked_mel: Tensor, silence_mask: Tensor) -> Tensor:
        x = self.proj(stacked_mel)
        ones = constant(np.ones((1, 1, 1), dtype=np.float16))
        keep = sub(ones, silence_mask)
        sil = reshape(self.learned_silence.value(), (1, 1, self.hidden_size))
        return self.embed_norm(add(mul(x, keep), mul(sil, silence_mask)))


class NemotronAudioLayer(nn.Model):
    def __init__(
        self,
        *,
        length: int,
        hidden_size: int,
        intermediate_size: int,
        heads: int,
        rotary_dim: int,
        theta: float,
        qk_norm: bool,
        attention_bits: int,
        ffn_bits: int,
        act_bits: int = 8,
    ) -> None:
        self.length = int(length)
        self.hidden_size = int(hidden_size)
        self.heads = int(heads)
        self.head_dim = self.hidden_size // self.heads
        self.rotary_dim = int(rotary_dim)
        self.qk_norm = bool(qk_norm)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = nn.LayerNorm(self.hidden_size, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
        attn_kw = _linear_kw(self.hidden_size, attention_bits, act_bits)
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False, **attn_kw)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False, **attn_kw)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False, **attn_kw)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=True, **attn_kw)
        if self.qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
            self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
        self.rope = RoPE()
        self.attn = ScaledDotProductAttention(scale=self.scale)
        self.norm2 = nn.LayerNorm(self.hidden_size, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
        self.up = nn.Linear(
            self.hidden_size, intermediate_size, bias=True, **_linear_kw(self.hidden_size, ffn_bits, act_bits)
        )
        self.down = nn.Linear(
            intermediate_size, self.hidden_size, bias=True, **_linear_kw(intermediate_size, ffn_bits, act_bits)
        )

        self.rope_cos = DerivedConstant(
            f"nemotron.rope.cos.l{self.length}.d{self.head_dim}.r{self.rotary_dim}",
            (1, 1, self.length, self.head_dim),
            "float16",
            _AudioRopeTable(self.length, self.head_dim, self.rotary_dim, theta, "cos"),
        )
        self.rope_sin = DerivedConstant(
            f"nemotron.rope.sin.l{self.length}.d{self.head_dim}.r{self.rotary_dim}",
            (1, 1, self.length, self.head_dim),
            "float16",
            _AudioRopeTable(self.length, self.head_dim, self.rotary_dim, theta, "sin"),
        )

        qkv_key = "attn.w_qkv.weight"
        bindings: dict[str, CheckpointBinding] = {
            "norm1.weight": CheckpointBinding("norm1.weight"),
            "norm1.bias": CheckpointBinding("norm1.bias"),
            "q_proj.weight": CheckpointBinding(
                f"{NEMOTRON_SYNTH_PREFIX}qkv_perm|{qkv_key}|0|{self.heads}|{self.head_dim}|{self.rotary_dim}",
            ),
            "k_proj.weight": CheckpointBinding(
                f"{NEMOTRON_SYNTH_PREFIX}qkv_perm|{qkv_key}|1|{self.heads}|{self.head_dim}|{self.rotary_dim}",
            ),
            "v_proj.weight": CheckpointBinding(
                f"{NEMOTRON_SYNTH_PREFIX}qkv_perm|{qkv_key}|2|{self.heads}|{self.head_dim}|{self.rotary_dim}",
            ),
            "out_proj.weight": CheckpointBinding("attn.out_proj.weight"),
            "out_proj.bias": CheckpointBinding("attn.out_proj.bias"),
            "norm2.weight": CheckpointBinding("norm2.weight"),
            "norm2.bias": CheckpointBinding("norm2.bias"),
            "up.weight": CheckpointBinding("ffn.net.0.weight"),
            "up.bias": CheckpointBinding("ffn.net.0.bias"),
            "down.weight": CheckpointBinding("ffn.net.3.weight"),
            "down.bias": CheckpointBinding("ffn.net.3.bias"),
        }
        if self.qk_norm:
            bindings.update(
                {
                    "q_norm.weight": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}norm_perm|attn.q_norm.weight|{self.head_dim}|{self.rotary_dim}",
                    ),
                    "q_norm.bias": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}norm_perm|attn.q_norm.bias|{self.head_dim}|{self.rotary_dim}",
                    ),
                    "k_norm.weight": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}norm_perm|attn.k_norm.weight|{self.head_dim}|{self.rotary_dim}",
                    ),
                    "k_norm.bias": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}norm_perm|attn.k_norm.bias|{self.head_dim}|{self.rotary_dim}",
                    ),
                }
            )
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, attention_mask: Tensor) -> Tensor:
        normed = self.norm1(hidden)
        q = transpose(reshape(self.q_proj(normed), (1, self.length, self.heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(reshape(self.k_proj(normed), (1, self.length, self.heads, self.head_dim)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(normed), (1, self.length, self.heads, self.head_dim)), (0, 2, 1, 3))
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        cos = self.rope_cos.value()
        sin = self.rope_sin.value()
        q = self.rope(q, cos, sin)
        k = self.rope(k, cos, sin)
        attn_h = self.attn(q, k, v, mask=attention_mask)
        attn_out = reshape(transpose(attn_h, (0, 2, 1, 3)), (1, self.length, self.hidden_size))
        hidden = add(hidden, self.out_proj(attn_out))
        ffn = self.down(gelu(self.up(self.norm2(hidden)), approximate=False))
        return add(hidden, ffn)


class NemotronFinalNorm(nn.Model):
    def __init__(self, *, prefix: str, hidden_size: int) -> None:
        self.final_norm = nn.LayerNorm(int(hidden_size), eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
        self.set_checkpoint_bindings(
            {
                "final_norm.weight": CheckpointBinding(f"{prefix}.final_norm.weight", absolute=True),
                "final_norm.bias": CheckpointBinding(f"{prefix}.final_norm.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.final_norm(hidden)


def build_audio_encoder_spec(
    metadata: dict[str, Any],
    *,
    kind: str,
    length: int,
    graph_name: str,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    act_bits: int = 8,
    streaming: bool = False,
) -> CraftGraphSpec:
    c = encoder_config(metadata, "asr_encoder" if kind == "asr_encoder" else "diar_encoder")
    prefix = "perception.encoder." + ("asr_encoder" if kind == "asr_encoder" else "diarization_model.encoder")
    hidden_size = int(c["hidden_size"])
    intermediate_size = int(c["intermediate_size"])
    heads = int(c["num_attention_heads"])
    head_dim = hidden_size // heads
    rotary_dim = int(head_dim * c["rope_parameters"]["partial_rotary_factor"])
    theta = float(c["rope_parameters"]["rope_theta"])
    num_layers = int(c["num_hidden_layers"])
    qk_norm = kind == "asr_encoder"
    attn_b = bits if attention_bits is None else attention_bits
    ffn_b = bits if ffn_bits is None else ffn_bits

    from tiiny_export.exporters.common.craft.graph import GraphBuilder

    inputs = {
        "stacked_mel": tir.TensorSpec((1, length, 1024)),
        "attention_mask": tir.TensorSpec((1, 1, 1, length)),
    }
    input_order = ["stacked_mel", "attention_mask"]
    if streaming:
        inputs["silence_mask"] = tir.TensorSpec((1, length, 1))
        input_order.append("silence_mask")
    outputs = {"encoder_features": tir.TensorSpec((1, length, hidden_size))}

    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)

    pre_cls = NemotronStreamingPreEncode if streaming else NemotronAudioPreEncode
    pre_stage = bindings.stage(
        pre_cls(prefix=prefix, hidden_size=hidden_size, bits=bits, act_bits=act_bits),
        prefix=f"{kind}_pre",
    )
    h_a = graph.buffer(tir.TensorSpec((1, length, hidden_size)), name="h_a")
    h_b = graph.buffer(tir.TensorSpec((1, length, hidden_size)), name="h_b")

    with graph.loop(1) as layer:
        pre_inputs = [graph.input("stacked_mel")]
        if streaming:
            pre_inputs.append(graph.input("silence_mask"))
        graph.call(pre_stage, *pre_inputs, outputs=(graph.view(h_a, (1, length, hidden_size)),), layer=layer)

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        layer_stage = bindings.stage(
            NemotronAudioLayer(
                length=length,
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                heads=heads,
                rotary_dim=rotary_dim,
                theta=theta,
                qk_norm=qk_norm,
                attention_bits=attn_b,
                ffn_bits=ffn_b,
                act_bits=act_bits,
            ),
            prefix=f"{prefix}.layers",
            indices=indices,
        )
        graph.call(
            layer_stage,
            graph.view(source, (1, length, hidden_size)),
            graph.input("attention_mask"),
            outputs=(graph.view(target, (1, length, hidden_size)),),
            layer=layer,
        )

    cur = append_ping_pong_layers(graph, (0, num_layers), h_a, h_b, emit_layer)

    out_buf = graph.buffer(tir.TensorSpec((1, length, hidden_size)), name="encoder_features")
    norm_stage = bindings.stage(NemotronFinalNorm(prefix=prefix, hidden_size=hidden_size), prefix=f"{kind}_norm")
    with graph.loop(1) as layer:
        graph.call(
            norm_stage,
            graph.view(cur, (1, length, hidden_size)),
            outputs=(graph.view(out_buf, (1, length, hidden_size)),),
            layer=layer,
        )

    built = bindings.finish(graph_name, kind, graph.build({"encoder_features": out_buf}), inputs, outputs)
    program = with_named_ports(built.program, input_order, ["encoder_features"])
    weight_group = "diar_encoder" if kind in ("diar_encoder", "diar_streaming") else kind
    return CraftGraphSpec(
        component=kind,
        bucket=length,
        name=graph_name,
        weight_group=weight_group,
        program=program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(),
        inputs=built.inputs,
        outputs=built.outputs,
    )


class NemotronFusionStage(nn.Model):
    def __init__(self, *, asr_hidden: int, llm_hidden: int, bits: int, act_bits: int = 8) -> None:
        self.norm = nn.LayerNorm(int(asr_hidden), eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
        self.proj = nn.Linear(
            int(asr_hidden), int(llm_hidden), bias=True, **_linear_kw(int(asr_hidden), bits, act_bits)
        )
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("perception.encoder.asr_norm.weight", absolute=True),
                "norm.bias": CheckpointBinding("perception.encoder.asr_norm.bias", absolute=True),
                "proj.weight": CheckpointBinding("perception.proj.weight", absolute=True),
                "proj.bias": CheckpointBinding("perception.proj.bias", absolute=True),
            }
        )

    def forward(self, asr_features: Tensor, speaker_embedding: Tensor) -> Tensor:
        return self.proj(add(self.norm(asr_features), speaker_embedding))


def build_fusion_spec(
    metadata: dict[str, Any],
    *,
    length: int,
    graph_name: str,
    bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    from tiiny_export.exporters.common.craft.graph import GraphBuilder

    asr_hidden = int(metadata["audio"]["asr_config"]["hidden_size"])
    llm_hidden = int(metadata["hidden_size"])
    inputs = {
        "asr_features": tir.TensorSpec((1, length, asr_hidden)),
        "speaker_embedding": tir.TensorSpec((1, length, asr_hidden)),
    }
    outputs = {"audio_embeddings": tir.TensorSpec((1, length, llm_hidden))}
    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    stage = bindings.stage(
        NemotronFusionStage(asr_hidden=asr_hidden, llm_hidden=llm_hidden, bits=bits, act_bits=act_bits),
        prefix="fusion",
    )
    out_buf = graph.buffer(tir.TensorSpec((1, length, llm_hidden)), name="audio_embeddings")
    with graph.loop(1) as layer:
        graph.call(
            stage,
            graph.input("asr_features"),
            graph.input("speaker_embedding"),
            outputs=(graph.view(out_buf, (1, length, llm_hidden)),),
            layer=layer,
        )
    built = bindings.finish(graph_name, "fusion", graph.build({"audio_embeddings": out_buf}), inputs, outputs)
    program = with_named_ports(built.program, ["asr_features", "speaker_embedding"], ["audio_embeddings"])
    return CraftGraphSpec(
        component="fusion",
        bucket=length,
        name=graph_name,
        weight_group="fusion",
        program=program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(),
        inputs=built.inputs,
        outputs=built.outputs,
    )


class NemotronTimestampHead(nn.Model):
    """Single-stage CTC timestamp upsampler + 2L padded-RoPE Transformer + classifier."""

    def __init__(
        self,
        *,
        cfg: dict[str, Any],
        length: int,
        attention_bits: int,
        ffn_bits: int,
        head_bits: int,
        act_bits: int = 8,
    ) -> None:
        self.length = int(length)
        self.width = int(cfg["hidden_size"])
        self.factor = int(cfg["upsampling_factor"])
        self.out_length = self.length * self.factor
        self.intermediate_size = int(cfg["intermediate_size"])
        self.heads = int(cfg["num_attention_heads"])
        self.orig_dim = self.width // self.heads
        self.padded_dim = int(cfg["padded_head_dim"])
        self.inner_width = self.heads * self.padded_dim
        self.rotary_dim = int(self.orig_dim * cfg["rope_parameters"]["partial_rotary_factor"])
        self.theta = float(cfg["rope_parameters"]["rope_theta"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.scale = 1.0 / math.sqrt(self.orig_dim)
        self.mean_scale = float(self.padded_dim) / float(self.orig_dim)
        ratio = float(self.orig_dim) / float(self.padded_dim)
        vocab = int(cfg["vocab_size"])
        padded_vocab = int(cfg["padded_vocab_size"])

        self.upsample = nn.Linear(
            self.width, self.factor * self.width, bias=True, **_linear_kw(self.width, head_bits, act_bits)
        )
        self.embed_norm = nn.LayerNorm(self.width, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
        self.rope = RoPE()
        self.attn = ScaledDotProductAttention(scale=self.scale)
        self.pad_mask = DerivedConstant(
            f"nemotron.ts.padmask.d{self.orig_dim}.r{self.rotary_dim}.p{self.padded_dim}",
            (1, 1, 1, self.padded_dim),
            "float16",
            _PaddingMaskConstant(self.orig_dim, self.rotary_dim, self.padded_dim),
        )
        self.rope_cos = DerivedConstant(
            f"nemotron.ts.rope.cos.l{self.out_length}.p{self.padded_dim}.r{self.rotary_dim}",
            (1, 1, self.out_length, self.padded_dim),
            "float16",
            _AudioRopeTable(self.out_length, self.padded_dim, self.rotary_dim, self.theta, "cos"),
        )
        self.rope_sin = DerivedConstant(
            f"nemotron.ts.rope.sin.l{self.out_length}.p{self.padded_dim}.r{self.rotary_dim}",
            (1, 1, self.out_length, self.padded_dim),
            "float16",
            _AudioRopeTable(self.out_length, self.padded_dim, self.rotary_dim, self.theta, "sin"),
        )

        bindings: dict[str, CheckpointBinding] = {
            "upsample.weight": CheckpointBinding(
                f"{NEMOTRON_SYNTH_PREFIX}upsample_w|ctc_timestamp.decoder.upsample.weight|{self.width}|{self.factor}",
                absolute=True,
            ),
            "upsample.bias": CheckpointBinding(
                f"{NEMOTRON_SYNTH_PREFIX}upsample_b|ctc_timestamp.decoder.upsample.bias|{self.factor}",
                absolute=True,
            ),
            "embed_norm.weight": CheckpointBinding(
                "ctc_timestamp.decoder.transformer.embed_norm.weight", absolute=True
            ),
            "embed_norm.bias": CheckpointBinding("ctc_timestamp.decoder.transformer.embed_norm.bias", absolute=True),
            "final_norm.weight": CheckpointBinding(
                "ctc_timestamp.decoder.transformer.final_norm.weight", absolute=True
            ),
            "final_norm.bias": CheckpointBinding("ctc_timestamp.decoder.transformer.final_norm.bias", absolute=True),
            "classifier.weight": CheckpointBinding(
                f"{NEMOTRON_SYNTH_PREFIX}cls_w|ctc_timestamp.decoder.decoder_layers.0.weight|{vocab}|{padded_vocab}",
                absolute=True,
            ),
            "classifier.bias": CheckpointBinding(
                f"{NEMOTRON_SYNTH_PREFIX}cls_b|ctc_timestamp.decoder.decoder_layers.0.bias|{vocab}|{padded_vocab}",
                absolute=True,
            ),
        }

        attn_kw = _linear_kw(self.width, attention_bits, act_bits)
        for i in range(self.num_layers):
            setattr(
                self,
                f"l{i}_norm1",
                nn.LayerNorm(self.width, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True),
            )
            setattr(self, f"l{i}_q_proj", nn.Linear(self.width, self.inner_width, bias=False, **attn_kw))
            setattr(self, f"l{i}_k_proj", nn.Linear(self.width, self.inner_width, bias=False, **attn_kw))
            setattr(self, f"l{i}_v_proj", nn.Linear(self.width, self.inner_width, bias=False, **attn_kw))
            setattr(
                self,
                f"l{i}_out_proj",
                nn.Linear(
                    self.inner_width, self.width, bias=True, **_linear_kw(self.inner_width, attention_bits, act_bits)
                ),
            )
            setattr(
                self,
                f"l{i}_q_norm",
                nn.LayerNorm(self.padded_dim, eps=1e-5 * ratio, elementwise_affine=True, bias=True, force_fp32=True),
            )
            setattr(
                self,
                f"l{i}_k_norm",
                nn.LayerNorm(self.padded_dim, eps=1e-5 * ratio, elementwise_affine=True, bias=True, force_fp32=True),
            )
            setattr(
                self,
                f"l{i}_norm2",
                nn.LayerNorm(self.width, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True),
            )
            setattr(
                self,
                f"l{i}_up",
                nn.Linear(self.width, self.intermediate_size, bias=True, **_linear_kw(self.width, ffn_bits, act_bits)),
            )
            setattr(
                self,
                f"l{i}_down",
                nn.Linear(
                    self.intermediate_size,
                    self.width,
                    bias=True,
                    **_linear_kw(self.intermediate_size, ffn_bits, act_bits),
                ),
            )

            lp = f"ctc_timestamp.decoder.transformer.layers.{i}"
            qkv_key = f"{lp}.attn.w_qkv.weight"
            bindings.update(
                {
                    f"l{i}_norm1.weight": CheckpointBinding(f"{lp}.norm1.weight", absolute=True),
                    f"l{i}_norm1.bias": CheckpointBinding(f"{lp}.norm1.bias", absolute=True),
                    f"l{i}_q_proj.weight": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}qkv_pad|{qkv_key}|0|{self.heads}|{self.orig_dim}|{self.rotary_dim}|{self.padded_dim}",
                        absolute=True,
                    ),
                    f"l{i}_k_proj.weight": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}qkv_pad|{qkv_key}|1|{self.heads}|{self.orig_dim}|{self.rotary_dim}|{self.padded_dim}",
                        absolute=True,
                    ),
                    f"l{i}_v_proj.weight": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}qkv_pad|{qkv_key}|2|{self.heads}|{self.orig_dim}|{self.rotary_dim}|{self.padded_dim}",
                        absolute=True,
                    ),
                    f"l{i}_out_proj.weight": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}out_pad|{lp}.attn.out_proj.weight|{self.heads}|{self.orig_dim}|{self.rotary_dim}|{self.padded_dim}",
                        absolute=True,
                    ),
                    f"l{i}_out_proj.bias": CheckpointBinding(f"{lp}.attn.out_proj.bias", absolute=True),
                    f"l{i}_q_norm.weight": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}norm_pad_w|{lp}.attn.q_norm.weight|{self.orig_dim}|{self.rotary_dim}|{self.padded_dim}",
                        absolute=True,
                    ),
                    f"l{i}_q_norm.bias": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}norm_pad_b|{lp}.attn.q_norm.bias|{self.orig_dim}|{self.rotary_dim}|{self.padded_dim}",
                        absolute=True,
                    ),
                    f"l{i}_k_norm.weight": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}norm_pad_w|{lp}.attn.k_norm.weight|{self.orig_dim}|{self.rotary_dim}|{self.padded_dim}",
                        absolute=True,
                    ),
                    f"l{i}_k_norm.bias": CheckpointBinding(
                        f"{NEMOTRON_SYNTH_PREFIX}norm_pad_b|{lp}.attn.k_norm.bias|{self.orig_dim}|{self.rotary_dim}|{self.padded_dim}",
                        absolute=True,
                    ),
                    f"l{i}_norm2.weight": CheckpointBinding(f"{lp}.norm2.weight", absolute=True),
                    f"l{i}_norm2.bias": CheckpointBinding(f"{lp}.norm2.bias", absolute=True),
                    f"l{i}_up.weight": CheckpointBinding(f"{lp}.ffn.net.0.weight", absolute=True),
                    f"l{i}_up.bias": CheckpointBinding(f"{lp}.ffn.net.0.bias", absolute=True),
                    f"l{i}_down.weight": CheckpointBinding(f"{lp}.ffn.net.3.weight", absolute=True),
                    f"l{i}_down.bias": CheckpointBinding(f"{lp}.ffn.net.3.bias", absolute=True),
                }
            )

        self.final_norm = nn.LayerNorm(self.width, eps=1e-5, elementwise_affine=True, bias=True, force_fp32=True)
        self.residual_scale = nn.Parameter(
            (1,),
            binding=CheckpointBinding(
                f"{NEMOTRON_SYNTH_PREFIX}scalar_f16|ctc_timestamp.decoder.residual_scale", absolute=True
            ),
        )
        self.classifier = nn.Linear(self.width, padded_vocab, bias=True, **_linear_kw(self.width, head_bits, act_bits))
        self.set_checkpoint_bindings(bindings)

    def _padded_norm(self, x: Tensor, norm: nn.LayerNorm) -> Tensor:
        mean = mul(reduce_mean(x, -1, keepdim=True), self.mean_scale)
        return norm(add(x, mul(mean, self.pad_mask.value())))

    def forward(self, asr_features: Tensor, attention_mask: Tensor) -> Tensor:
        upsampled = reshape(self.upsample(asr_features), (1, self.out_length, self.width))
        hidden = self.embed_norm(upsampled)
        cos = self.rope_cos.value()
        sin = self.rope_sin.value()
        for i in range(self.num_layers):
            normed = getattr(self, f"l{i}_norm1")(hidden)
            q = transpose(
                reshape(getattr(self, f"l{i}_q_proj")(normed), (1, self.out_length, self.heads, self.padded_dim)),
                (0, 2, 1, 3),
            )
            k = transpose(
                reshape(getattr(self, f"l{i}_k_proj")(normed), (1, self.out_length, self.heads, self.padded_dim)),
                (0, 2, 1, 3),
            )
            v = transpose(
                reshape(getattr(self, f"l{i}_v_proj")(normed), (1, self.out_length, self.heads, self.padded_dim)),
                (0, 2, 1, 3),
            )
            q = self.rope(self._padded_norm(q, getattr(self, f"l{i}_q_norm")), cos, sin)
            k = self.rope(self._padded_norm(k, getattr(self, f"l{i}_k_norm")), cos, sin)
            attn_h = self.attn(q, k, v, mask=attention_mask)
            attn_out = reshape(transpose(attn_h, (0, 2, 1, 3)), (1, self.out_length, self.inner_width))
            hidden = add(hidden, getattr(self, f"l{i}_out_proj")(attn_out))
            ffn = getattr(self, f"l{i}_down")(
                gelu(getattr(self, f"l{i}_up")(getattr(self, f"l{i}_norm2")(hidden)), approximate=False)
            )
            hidden = add(hidden, ffn)
        scale = reshape(self.residual_scale.value(), (1, 1, 1))
        return self.classifier(add(upsampled, mul(self.final_norm(hidden), scale)))


def build_timestamp_head_spec(
    ts_cfg: dict[str, Any],
    *,
    length: int,
    graph_name: str,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    head_bits: int | None = None,
    act_bits: int = 8,
) -> CraftGraphSpec:
    from tiiny_export.exporters.common.craft.graph import GraphBuilder

    width = int(ts_cfg["hidden_size"])
    factor = int(ts_cfg["upsampling_factor"])
    out_length = length * factor
    padded_vocab = int(ts_cfg["padded_vocab_size"])

    inputs = {
        "asr_features": tir.TensorSpec((1, length, width)),
        "attention_mask": tir.TensorSpec((1, 1, 1, out_length)),
    }
    outputs = {"ctc_logits": tir.TensorSpec((1, out_length, padded_vocab))}
    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)
    stage = bindings.stage(
        NemotronTimestampHead(
            cfg=ts_cfg,
            length=length,
            attention_bits=bits if attention_bits is None else attention_bits,
            ffn_bits=bits if ffn_bits is None else ffn_bits,
            head_bits=bits if head_bits is None else head_bits,
            act_bits=act_bits,
        ),
        prefix="ts_head",
    )
    out_val = graph.call(stage, graph.input("asr_features"), graph.input("attention_mask"))
    built = bindings.finish(graph_name, "timestamp_head", graph.build({"ctc_logits": out_val}), inputs, outputs)
    program = with_named_ports(built.program, ["asr_features", "attention_mask"], ["ctc_logits"])
    return CraftGraphSpec(
        component="timestamp_head",
        bucket=length,
        name=graph_name,
        weight_group="timestamp_head",
        program=program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(),
        inputs=built.inputs,
        outputs=built.outputs,
    )
