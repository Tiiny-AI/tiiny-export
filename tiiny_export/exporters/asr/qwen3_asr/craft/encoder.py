"""Native Craft graph builder for Qwen3-ASR Audio Encoder."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import tiiny_ir as tir

from tiiny_craft import (
    ActivationQuantization,
    CheckpointBinding,
    DerivedConstant,
    QuantizationPolicy,
    Tensor,
    WeightQuantization,
    add,
    component,
    gelu,
    masked_add,
    matmul,
    mul,
    nn,
    reshape,
    softmax,
    transpose,
)
from tiiny_export.exporters.common.craft import (
    ComponentGraph,
    CraftGraphSpec,
    GraphBuilder,
    default_cpp_v2_build_options,
)

from .config import Qwen3ASREncoderCraftConfig, feat_extract_output_length


def _linear_kw(in_features: int, bits: int, act_bits: int = 8) -> dict[str, object]:
    if int(in_features) % 64 != 0:
        return {"precision": None}
    return {
        "precision": QuantizationPolicy(
            weights=WeightQuantization(bits),
            activations=ActivationQuantization(bits=act_bits),
        )
    }


@dataclass(frozen=True)
class SinusoidPosTable:
    length: int
    channels: int
    max_timescale: float = 10000.0

    def build(self) -> np.ndarray:
        half = self.channels // 2
        log_inc = math.log(self.max_timescale) / (half - 1)
        inv = np.exp(-log_inc * np.arange(half, dtype=np.float32))
        scaled = np.arange(self.length, dtype=np.float32)[:, None] * inv[None, :]
        table = np.concatenate((np.sin(scaled), np.cos(scaled)), axis=1)
        return np.ascontiguousarray(table[None, :, :].astype(np.float16))


class Qwen3ASREncoderFrontend(nn.Model):
    def __init__(self, cfg: Qwen3ASREncoderCraftConfig, *, seq_len: int, linear_bits: int, act_bits: int = 8) -> None:
        self.seq_len = int(seq_len)
        self.num_mel_bins = cfg.num_mel_bins
        self.chunk_len = cfg.chunk_length
        assert self.seq_len % self.chunk_len == 0
        self.chunk_num = self.seq_len // self.chunk_len
        self.feat_len = feat_extract_output_length(self.seq_len)
        self.chunk_feat = self.feat_len // self.chunk_num
        self.d_model = cfg.d_model
        self.conv_out_in = cfg.conv_out_in_features

        c = cfg.downsample_hidden_size
        self.conv2d1 = nn.Conv2d(1, c, 3, stride=2, padding=1, bias=True, precision=None)
        self.conv2d2 = nn.Conv2d(c, c, 3, stride=2, padding=1, bias=True, precision=None)
        self.conv2d3 = nn.Conv2d(c, c, 3, stride=2, padding=1, bias=True, precision=None)
        self.conv_out = nn.Linear(
            self.conv_out_in, cfg.d_model, bias=False, **_linear_kw(self.conv_out_in, linear_bits, act_bits)
        )
        self.pos_emb = DerivedConstant(
            f"qwen3_asr.enc.pos.l{self.chunk_feat}.d{cfg.d_model}",
            (1, self.chunk_feat, cfg.d_model),
            "float16",
            SinusoidPosTable(self.chunk_feat, cfg.d_model),
        )
        prefix = "thinker.audio_tower"
        self.set_checkpoint_bindings(
            {
                "conv2d1.weight": CheckpointBinding(f"{prefix}.conv2d1.weight", absolute=True),
                "conv2d1.bias": CheckpointBinding(f"{prefix}.conv2d1.bias", absolute=True),
                "conv2d2.weight": CheckpointBinding(f"{prefix}.conv2d2.weight", absolute=True),
                "conv2d2.bias": CheckpointBinding(f"{prefix}.conv2d2.bias", absolute=True),
                "conv2d3.weight": CheckpointBinding(f"{prefix}.conv2d3.weight", absolute=True),
                "conv2d3.bias": CheckpointBinding(f"{prefix}.conv2d3.bias", absolute=True),
                "conv_out.weight": CheckpointBinding(f"{prefix}.conv_out.weight", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, input_features: Tensor) -> Tensor:
        # input_features: (128, seq_len) -> (chunk_num, 1, 128, chunk_len)
        x = transpose(input_features, (1, 0))
        x = reshape(x, (self.chunk_num, self.chunk_len, self.num_mel_bins))
        x = reshape(transpose(x, (0, 2, 1)), (self.chunk_num, 1, self.num_mel_bins, self.chunk_len))
        x = gelu(self.conv2d1(x), approximate=False)
        x = gelu(self.conv2d2(x), approximate=False)
        x = gelu(self.conv2d3(x), approximate=False)
        # (chunk_num, C, H', W') -> (chunk_num, W', C * H')
        x = reshape(transpose(x, (0, 3, 1, 2)), (self.chunk_num, self.chunk_feat, self.conv_out_in))
        x = add(self.conv_out(x), self.pos_emb.value())
        return reshape(x, (1, self.feat_len, self.d_model))


class Qwen3ASREncoderLayer(nn.Model):
    def __init__(
        self,
        cfg: Qwen3ASREncoderCraftConfig,
        *,
        layer_idx: int,
        feat_len: int,
        attention_bits: int,
        ffn_bits: int,
        act_bits: int = 8,
    ) -> None:
        self.feat_len = int(feat_len)
        self.heads = cfg.encoder_attention_heads
        self.head_dim = cfg.head_dim
        self.d_model = cfg.d_model
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.self_attn_layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        attn_kw = _linear_kw(cfg.d_model, attention_bits, act_bits)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **attn_kw)

        self.final_layer_norm = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.fc1 = nn.Linear(cfg.d_model, cfg.encoder_ffn_dim, bias=True, **_linear_kw(cfg.d_model, ffn_bits, act_bits))
        self.fc2 = nn.Linear(
            cfg.encoder_ffn_dim, cfg.d_model, bias=True, **_linear_kw(cfg.encoder_ffn_dim, ffn_bits, act_bits)
        )

        p = f"thinker.audio_tower.layers.{layer_idx}"
        self.set_checkpoint_bindings(
            {
                "self_attn_layer_norm.weight": CheckpointBinding(f"{p}.self_attn_layer_norm.weight", absolute=True),
                "self_attn_layer_norm.bias": CheckpointBinding(f"{p}.self_attn_layer_norm.bias", absolute=True),
                "q_proj.weight": CheckpointBinding(f"{p}.self_attn.q_proj.weight", absolute=True),
                "q_proj.bias": CheckpointBinding(f"{p}.self_attn.q_proj.bias", absolute=True),
                "k_proj.weight": CheckpointBinding(f"{p}.self_attn.k_proj.weight", absolute=True),
                "k_proj.bias": CheckpointBinding(f"{p}.self_attn.k_proj.bias", absolute=True),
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
    def forward(self, hidden: Tensor, inf_mask: Tensor) -> Tensor:
        normed = self.self_attn_layer_norm(hidden)
        q = transpose(reshape(self.q_proj(normed), (1, self.feat_len, self.heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(reshape(self.k_proj(normed), (1, self.feat_len, self.heads, self.head_dim)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(normed), (1, self.feat_len, self.heads, self.head_dim)), (0, 2, 1, 3))
        scores = masked_add(matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2))), inf_mask)
        probs = softmax(scores, dim=-1)
        attn = reshape(transpose(matmul(probs, v), (0, 2, 1, 3)), (1, self.feat_len, self.d_model))
        hidden = add(hidden, self.out_proj(attn))
        ffn = self.fc2(gelu(self.fc1(self.final_layer_norm(hidden)), approximate=False))
        return add(hidden, ffn)


class Qwen3ASREncoderPost(nn.Model):
    def __init__(self, cfg: Qwen3ASREncoderCraftConfig, *, head_bits: int, act_bits: int = 8) -> None:
        self.ln_post = nn.LayerNorm(
            cfg.d_model, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.proj1 = nn.Linear(cfg.d_model, cfg.d_model, bias=True, **_linear_kw(cfg.d_model, head_bits, act_bits))
        self.proj2 = nn.Linear(cfg.d_model, cfg.output_dim, bias=True, **_linear_kw(cfg.d_model, head_bits, act_bits))
        p = "thinker.audio_tower"
        self.set_checkpoint_bindings(
            {
                "ln_post.weight": CheckpointBinding(f"{p}.ln_post.weight", absolute=True),
                "ln_post.bias": CheckpointBinding(f"{p}.ln_post.bias", absolute=True),
                "proj1.weight": CheckpointBinding(f"{p}.proj1.weight", absolute=True),
                "proj1.bias": CheckpointBinding(f"{p}.proj1.bias", absolute=True),
                "proj2.weight": CheckpointBinding(f"{p}.proj2.weight", absolute=True),
                "proj2.bias": CheckpointBinding(f"{p}.proj2.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        return self.proj2(gelu(self.proj1(self.ln_post(hidden)), approximate=False))


def build_qwen3_asr_encoder(
    cfg: Qwen3ASREncoderCraftConfig,
    *,
    seq_len: int,
    graph_name: str,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
) -> ComponentGraph:
    feat_len = feat_extract_output_length(seq_len)
    inputs = {
        "input_features": tir.TensorSpec((cfg.num_mel_bins, seq_len)),
        "inf_mask": tir.TensorSpec((1, 1, 1, feat_len)),
    }
    outputs = {"audio_embeds": tir.TensorSpec((1, feat_len, cfg.output_dim))}

    builder = GraphBuilder(8)
    graph = tir.GraphBuilder(inputs)
    input_features, inf_mask = graph.inputs

    h = graph.call(
        builder.stage(
            Qwen3ASREncoderFrontend(cfg, seq_len=seq_len, linear_bits=head_bits, act_bits=act_bits),
            prefix="frontend",
        ),
        input_features,
    )
    for idx in range(cfg.encoder_layers):
        h = graph.call(
            builder.stage(
                Qwen3ASREncoderLayer(
                    cfg,
                    layer_idx=idx,
                    feat_len=feat_len,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    act_bits=act_bits,
                ),
                prefix=f"layers.{idx}",
            ),
            h,
            inf_mask,
        )
    out = graph.call(builder.stage(Qwen3ASREncoderPost(cfg, head_bits=head_bits, act_bits=act_bits), prefix="post"), h)
    return builder.finish(
        graph_name,
        "encoder",
        graph.build({"audio_embeds": out}),
        inputs,
        outputs,
    )


def build_qwen3_asr_encoder_spec(
    cfg: Qwen3ASREncoderCraftConfig,
    *,
    bucket: int,
    graph_name: str,
    seq_len: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    built = build_qwen3_asr_encoder(
        cfg,
        seq_len=seq_len,
        graph_name=graph_name,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        act_bits=act_bits,
    )
    return CraftGraphSpec(
        component="encoder",
        bucket=bucket,
        name=built.name,
        weight_group="encoder",
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=0),
        inputs=built.inputs,
        outputs=built.outputs,
    )
