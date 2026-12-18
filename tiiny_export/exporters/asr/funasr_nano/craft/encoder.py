"""Native Craft graph builder for Fun-ASR-Nano SenseVoiceEncoderSmall + Transformer Adaptor."""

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
    Slice,
    Tensor,
    TensorTransform,
    WeightQuantization,
    add,
    component,
    mul,
    nn,
    relu,
    reshape,
    transpose,
)
from tiiny_craft.nn import FlashAttention
from tiiny_export.exporters.common.craft import (
    ComponentGraph,
    CraftGraphSpec,
    GraphBuilder,
    default_cpp_v2_build_options,
)

from .config import FunASRNanoEncoderCraftConfig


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
class FunASRSinusoidPosTable:
    seq_len: int
    dim: int

    def build(self) -> np.ndarray:
        positions = np.arange(1, self.seq_len + 1, dtype=np.float32)
        half = self.dim // 2
        log_inc = math.log(10000.0) / (half - 1)
        inv = np.exp(-log_inc * np.arange(half, dtype=np.float32))
        scaled = positions[:, None] * inv[None, :]
        table = np.concatenate((np.sin(scaled), np.cos(scaled)), axis=1)
        return np.ascontiguousarray(table[None, :, :].astype(np.float16))


class FunASREncoderEntry(nn.Model):
    def __init__(self, cfg: FunASRNanoEncoderCraftConfig, *, seq_len: int) -> None:
        self.scale = math.sqrt(float(cfg.output_size))
        self.pos_emb = DerivedConstant(
            f"funasr_nano.pos.l{seq_len}.d{cfg.input_dim}",
            (1, seq_len, cfg.input_dim),
            "float16",
            FunASRSinusoidPosTable(seq_len, cfg.input_dim),
        )

    @component(checkpoint="")
    def forward(self, xs_pad: Tensor) -> Tensor:
        return add(mul(xs_pad, self.scale), self.pos_emb.value())


class SANMEncoderLayer(nn.Model):
    def __init__(
        self,
        cfg: FunASRNanoEncoderCraftConfig,
        *,
        in_size: int,
        weight_prefix: str,
        seq_len: int,
        attention_bits: int,
        ffn_bits: int,
        act_bits: int = 8,
    ) -> None:
        self.in_size = int(in_size)
        self.size = cfg.output_size
        self.seq_len = int(seq_len)
        self.heads = cfg.attention_heads
        self.d_k = cfg.head_dim
        self.scale = 1.0 / math.sqrt(self.d_k)
        self.has_residual = self.in_size == self.size

        self.norm1 = nn.LayerNorm(
            self.in_size, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.linear_q_k_v = nn.Linear(
            self.in_size, self.size * 3, bias=True, **_linear_kw(self.in_size, attention_bits, act_bits)
        )
        pad = (cfg.kernel_size - 1) // 2
        self.fsmn_block = nn.Conv2d(
            self.size,
            self.size,
            (1, cfg.kernel_size),
            padding=(0, pad),
            groups=self.size,
            bias=False,
            precision=None,
        )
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
        self.linear_out = nn.Linear(self.size, self.size, bias=True, **_linear_kw(self.size, attention_bits, act_bits))
        self.norm2 = nn.LayerNorm(
            self.size, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True
        )
        self.w_1 = nn.Linear(self.size, cfg.linear_units, bias=True, **_linear_kw(self.size, ffn_bits, act_bits))
        self.w_2 = nn.Linear(cfg.linear_units, self.size, bias=True, **_linear_kw(cfg.linear_units, ffn_bits, act_bits))

        p = weight_prefix
        self.set_checkpoint_bindings(
            {
                "norm1.weight": CheckpointBinding(f"{p}.norm1.weight", absolute=True),
                "norm1.bias": CheckpointBinding(f"{p}.norm1.bias", absolute=True),
                "linear_q_k_v.weight": CheckpointBinding(f"{p}.self_attn.linear_q_k_v.weight", absolute=True),
                "linear_q_k_v.bias": CheckpointBinding(f"{p}.self_attn.linear_q_k_v.bias", absolute=True),
                "fsmn_block.weight": CheckpointBinding(
                    f"{p}.self_attn.fsmn_block.weight",
                    (TensorTransform("reshape", (self.size, 1, 1, cfg.kernel_size)),),
                    absolute=True,
                ),
                "linear_out.weight": CheckpointBinding(f"{p}.self_attn.linear_out.weight", absolute=True),
                "linear_out.bias": CheckpointBinding(f"{p}.self_attn.linear_out.bias", absolute=True),
                "norm2.weight": CheckpointBinding(f"{p}.norm2.weight", absolute=True),
                "norm2.bias": CheckpointBinding(f"{p}.norm2.bias", absolute=True),
                "w_1.weight": CheckpointBinding(f"{p}.feed_forward.w_1.weight", absolute=True),
                "w_1.bias": CheckpointBinding(f"{p}.feed_forward.w_1.bias", absolute=True),
                "w_2.weight": CheckpointBinding(f"{p}.feed_forward.w_2.weight", absolute=True),
                "w_2.bias": CheckpointBinding(f"{p}.feed_forward.w_2.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, x: Tensor, zero_mask: Tensor, inf_mask: Tensor) -> Tensor:
        residual = x
        h = self.norm1(x)
        qkv = self.linear_q_k_v(h)
        q = Slice(2, 0, self.size)(qkv)
        k = Slice(2, self.size, self.size * 2)(qkv)
        v = Slice(2, self.size * 2, self.size * 3)(qkv)

        # FSMN depthwise conv branch on v * zero_mask
        v_masked = mul(v, zero_mask)
        v_4d = reshape(transpose(v_masked, (0, 2, 1)), (1, self.size, 1, self.seq_len))
        fsmn = transpose(reshape(self.fsmn_block(v_4d), (1, self.size, self.seq_len)), (0, 2, 1))
        fsmn_mem = mul(add(fsmn, v_masked), zero_mask)

        qh = transpose(reshape(q, (1, self.seq_len, self.heads, self.d_k)), (0, 2, 1, 3))
        kh = transpose(reshape(k, (1, self.seq_len, self.heads, self.d_k)), (0, 2, 1, 3))
        vh = transpose(reshape(v, (1, self.seq_len, self.heads, self.d_k)), (0, 2, 1, 3))
        attn_h = self.attn(qh, kh, vh, mask=inf_mask)
        attn = self.linear_out(reshape(transpose(attn_h, (0, 2, 1, 3)), (1, self.seq_len, self.size)))
        attn_out = add(attn, fsmn_mem)
        x = add(residual, attn_out) if self.has_residual else attn_out
        ffn = self.w_2(relu(self.w_1(self.norm2(x))))
        return add(x, ffn)


class NormStage(nn.Model):
    def __init__(self, dim: int, eps: float, weight_prefix: str) -> None:
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=True, bias=True, force_fp32=True)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding(f"{weight_prefix}.weight", absolute=True),
                "norm.bias": CheckpointBinding(f"{weight_prefix}.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x)


class AdaptorProj(nn.Model):
    def __init__(self, cfg: FunASRNanoEncoderCraftConfig, *, head_bits: int, act_bits: int = 8) -> None:
        self.linear1 = nn.Linear(
            cfg.output_size, cfg.adaptor_ffn_dim, bias=True, **_linear_kw(cfg.output_size, head_bits, act_bits)
        )
        self.linear2 = nn.Linear(
            cfg.adaptor_ffn_dim, cfg.adaptor_llm_dim, bias=True, **_linear_kw(cfg.adaptor_ffn_dim, head_bits, act_bits)
        )
        self.set_checkpoint_bindings(
            {
                "linear1.weight": CheckpointBinding("audio_adaptor.linear1.weight", absolute=True),
                "linear1.bias": CheckpointBinding("audio_adaptor.linear1.bias", absolute=True),
                "linear2.weight": CheckpointBinding("audio_adaptor.linear2.weight", absolute=True),
                "linear2.bias": CheckpointBinding("audio_adaptor.linear2.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(relu(self.linear1(x)))


class AdaptorBlock(nn.Model):
    def __init__(
        self,
        cfg: FunASRNanoEncoderCraftConfig,
        *,
        block_idx: int,
        seq_len: int,
        attention_bits: int,
        ffn_bits: int,
        act_bits: int = 8,
    ) -> None:
        self.seq_len = int(seq_len)
        self.dim = cfg.adaptor_llm_dim
        self.heads = cfg.adaptor_heads
        self.d_k = cfg.adaptor_head_dim
        self.scale = 1.0 / math.sqrt(self.d_k)

        self.norm1 = nn.LayerNorm(self.dim, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True)
        attn_kw = _linear_kw(self.dim, attention_bits, act_bits)
        self.linear_q = nn.Linear(self.dim, self.dim, bias=True, **attn_kw)
        self.linear_k = nn.Linear(self.dim, self.dim, bias=True, **attn_kw)
        self.linear_v = nn.Linear(self.dim, self.dim, bias=True, **attn_kw)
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
        self.linear_out = nn.Linear(self.dim, self.dim, bias=True, **attn_kw)
        self.norm2 = nn.LayerNorm(self.dim, eps=cfg.layer_norm_eps, elementwise_affine=True, bias=True, force_fp32=True)
        self.w_1 = nn.Linear(self.dim, cfg.adaptor_block_ffn_dim, bias=True, **_linear_kw(self.dim, ffn_bits, act_bits))
        self.w_2 = nn.Linear(
            cfg.adaptor_block_ffn_dim, self.dim, bias=True, **_linear_kw(cfg.adaptor_block_ffn_dim, ffn_bits, act_bits)
        )

        p = f"audio_adaptor.blocks.{block_idx}"
        self.set_checkpoint_bindings(
            {
                "norm1.weight": CheckpointBinding(f"{p}.norm1.weight", absolute=True),
                "norm1.bias": CheckpointBinding(f"{p}.norm1.bias", absolute=True),
                "linear_q.weight": CheckpointBinding(f"{p}.self_attn.linear_q.weight", absolute=True),
                "linear_q.bias": CheckpointBinding(f"{p}.self_attn.linear_q.bias", absolute=True),
                "linear_k.weight": CheckpointBinding(f"{p}.self_attn.linear_k.weight", absolute=True),
                "linear_k.bias": CheckpointBinding(f"{p}.self_attn.linear_k.bias", absolute=True),
                "linear_v.weight": CheckpointBinding(f"{p}.self_attn.linear_v.weight", absolute=True),
                "linear_v.bias": CheckpointBinding(f"{p}.self_attn.linear_v.bias", absolute=True),
                "linear_out.weight": CheckpointBinding(f"{p}.self_attn.linear_out.weight", absolute=True),
                "linear_out.bias": CheckpointBinding(f"{p}.self_attn.linear_out.bias", absolute=True),
                "norm2.weight": CheckpointBinding(f"{p}.norm2.weight", absolute=True),
                "norm2.bias": CheckpointBinding(f"{p}.norm2.bias", absolute=True),
                "w_1.weight": CheckpointBinding(f"{p}.feed_forward.w_1.weight", absolute=True),
                "w_1.bias": CheckpointBinding(f"{p}.feed_forward.w_1.bias", absolute=True),
                "w_2.weight": CheckpointBinding(f"{p}.feed_forward.w_2.weight", absolute=True),
                "w_2.bias": CheckpointBinding(f"{p}.feed_forward.w_2.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, x: Tensor, inf_mask: Tensor) -> Tensor:
        h = self.norm1(x)
        q = transpose(reshape(self.linear_q(h), (1, self.seq_len, self.heads, self.d_k)), (0, 2, 1, 3))
        k = transpose(reshape(self.linear_k(h), (1, self.seq_len, self.heads, self.d_k)), (0, 2, 1, 3))
        v = transpose(reshape(self.linear_v(h), (1, self.seq_len, self.heads, self.d_k)), (0, 2, 1, 3))
        attn_h = self.attn(q, k, v, mask=inf_mask)
        attn = self.linear_out(reshape(transpose(attn_h, (0, 2, 1, 3)), (1, self.seq_len, self.dim)))
        x = add(x, attn)
        return add(x, self.w_2(relu(self.w_1(self.norm2(x)))))


def build_funasr_nano_encoder(
    cfg: FunASRNanoEncoderCraftConfig,
    *,
    seq_len: int,
    graph_name: str,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
) -> ComponentGraph:
    inputs = {
        "xs_pad": tir.TensorSpec((1, seq_len, cfg.input_dim)),
        "zero_mask": tir.TensorSpec((1, seq_len, 1)),
        "inf_mask": tir.TensorSpec((1, 1, 1, seq_len)),
    }
    outputs = {"audio_embeds": tir.TensorSpec((1, seq_len, cfg.adaptor_llm_dim))}

    builder = GraphBuilder(8)
    graph = tir.GraphBuilder(inputs)
    xs_pad, zero_mask, inf_mask = graph.inputs

    h = graph.call(builder.stage(FunASREncoderEntry(cfg, seq_len=seq_len), prefix="entry"), xs_pad)
    h = graph.call(
        builder.stage(
            SANMEncoderLayer(
                cfg,
                in_size=cfg.input_dim,
                weight_prefix="audio_encoder.encoders0.0",
                seq_len=seq_len,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
                act_bits=act_bits,
            ),
            prefix="encoders0.0",
        ),
        h,
        zero_mask,
        inf_mask,
    )
    for idx in range(cfg.num_blocks - 1):
        h = graph.call(
            builder.stage(
                SANMEncoderLayer(
                    cfg,
                    in_size=cfg.output_size,
                    weight_prefix=f"audio_encoder.encoders.{idx}",
                    seq_len=seq_len,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    act_bits=act_bits,
                ),
                prefix=f"layers.{idx}",
            ),
            h,
            zero_mask,
            inf_mask,
        )
    h = graph.call(
        builder.stage(NormStage(cfg.output_size, cfg.layer_norm_eps, "audio_encoder.after_norm"), prefix="after_norm"),
        h,
    )
    for idx in range(cfg.tp_blocks):
        h = graph.call(
            builder.stage(
                SANMEncoderLayer(
                    cfg,
                    in_size=cfg.output_size,
                    weight_prefix=f"audio_encoder.tp_encoders.{idx}",
                    seq_len=seq_len,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    act_bits=act_bits,
                ),
                prefix=f"layers.{cfg.num_blocks - 1 + idx}",
            ),
            h,
            zero_mask,
            inf_mask,
        )
    h = graph.call(
        builder.stage(NormStage(cfg.output_size, cfg.layer_norm_eps, "audio_encoder.tp_norm"), prefix="tp_norm"),
        h,
    )
    h = graph.call(builder.stage(AdaptorProj(cfg, head_bits=head_bits, act_bits=act_bits), prefix="adaptor.proj"), h)
    for idx in range(cfg.adaptor_n_layer):
        h = graph.call(
            builder.stage(
                AdaptorBlock(
                    cfg,
                    block_idx=idx,
                    seq_len=seq_len,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    act_bits=act_bits,
                ),
                prefix=f"adaptor.blocks.{idx}",
            ),
            h,
            inf_mask,
        )
    return builder.finish(
        graph_name,
        "encoder",
        graph.build({"audio_embeds": h}),
        inputs,
        outputs,
    )


def build_funasr_nano_encoder_spec(
    cfg: FunASRNanoEncoderCraftConfig,
    *,
    bucket: int,
    graph_name: str,
    seq_len: int,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    built = build_funasr_nano_encoder(
        cfg,
        seq_len=seq_len,
        graph_name=graph_name,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
        act_bits=act_bits,
    )
    return CraftGraphSpec(
        component="audio_encoder",
        bucket=bucket,
        name=built.name,
        weight_group="encoder",
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=2),
        inputs=built.inputs,
        outputs=built.outputs,
    )
