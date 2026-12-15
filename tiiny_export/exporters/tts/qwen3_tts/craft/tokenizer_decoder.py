"""Craft streaming 12Hz tokenizer decoder and stateless vocoder postprocessor for Qwen3-TTS."""

from __future__ import annotations

import math
from math import ceil

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    ProgramDefinition,
    RoPE,
    Slice,
    SnakeBeta,
    Tensor,
    TensorTransform,
    add,
    clip,
    component,
    concat,
    define,
    gelu,
    group_matmul,
    masked_add,
    mul,
    nn,
    pad,
    program,
    reduce_sum,
    reshape,
    softmax,
    transpose,
)
from tiiny_craft.weights.policy import ActivationQuantization, QuantizationPolicy, WeightQuantization
from tiiny_export.exporters.common.craft import (
    CachePorts,
    CraftGraphSpec,
    SharedPorts,
    default_cpp_v2_build_options,
    kv_cache_ports,
    shared_length_ports,
)
from tiiny_export.exporters.common.craft.graph import (
    ComponentGraph,
    GraphBuilder,
    polyphase_bias_transforms,
    polyphase_conv_transpose1d_transforms,
    unpack_polyphase_conv1d,
)

from .config import Qwen3TTSTokenizerDecoderCraftConfig
from .talker import Qwen3RopeTable, Qwen3SwiGLUMLP, qwen3_linear


# Protect the low-amplitude residuals in the streaming decoder before the waveform upsampler.
_DECODER_INT8 = QuantizationPolicy(weights=WeightQuantization(bits=8), activations=ActivationQuantization(bits=16))


class _SnakeBeta(nn.Module):
    """Stable SnakeBeta activation backed by native ``tiiny_craft.SnakeBeta``."""

    def __init__(self, channels: int) -> None:
        self.alpha_exp = nn.Parameter((1, channels, 1))
        self.beta_safe = nn.Parameter((1, channels, 1))
        self.op = SnakeBeta(eps=0.0)
        self.set_checkpoint_bindings(
            {
                "alpha_exp": CheckpointBinding("snake_alpha_exp"),
                "beta_safe": CheckpointBinding("snake_beta_safe"),
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.op(x, self.alpha_exp.value(), self.beta_safe.value())


class StreamingRVQEntry(nn.Model):
    """Sum SplitRVQ code embeddings and run causal pre_conv with 2-frame history cache."""

    def __init__(self, cfg: Qwen3TTSTokenizerDecoderCraftConfig, *, chunk_size: int, head_bits: int = 8) -> None:
        self.num_quantizers = cfg.num_quantizers
        self.embedding_dim = cfg.embedding_dim
        self.codebook_dim = cfg.codebook_dim
        self.latent_dim = cfg.latent_dim
        self.chunk_size = chunk_size
        hist = cfg.pre_conv_history

        precision = _DECODER_INT8 if head_bits == 8 else None
        self.rvq_first_proj = nn.Conv2d(cfg.embedding_dim, cfg.codebook_dim, (1, 1), bias=False, precision=precision)
        self.rvq_rest_proj = nn.Conv2d(cfg.embedding_dim, cfg.codebook_dim, (1, 1), bias=False, precision=precision)
        self.pre_conv = nn.Conv2d(cfg.codebook_dim, cfg.latent_dim, (1, 3), bias=True, precision=precision)
        self.hist = hist

        self.set_checkpoint_bindings(
            {
                "rvq_first_proj.weight": CheckpointBinding(
                    "decoder.quantizer.rvq_first.output_proj.weight",
                    (TensorTransform("reshape", (cfg.codebook_dim, cfg.embedding_dim, 1, 1)),),
                    absolute=True,
                ),
                "rvq_rest_proj.weight": CheckpointBinding(
                    "decoder.quantizer.rvq_rest.output_proj.weight",
                    (TensorTransform("reshape", (cfg.codebook_dim, cfg.embedding_dim, 1, 1)),),
                    absolute=True,
                ),
                "pre_conv.weight": CheckpointBinding(
                    "decoder.pre_conv.conv.weight",
                    (TensorTransform("reshape", (cfg.latent_dim, cfg.codebook_dim, 1, 3)),),
                    absolute=True,
                ),
                "pre_conv.bias": CheckpointBinding("decoder.pre_conv.conv.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, code_embeds: Tensor, pre_conv_cache: Tensor) -> tuple[Tensor, Tensor]:
        t = self.chunk_size
        first_emb = transpose(Slice(0, 0, 1)(code_embeds), (0, 2, 1))
        rest_emb = transpose(reduce_sum(Slice(0, 1, self.num_quantizers)(code_embeds), dim=0, keepdim=True), (0, 2, 1))
        first_4d = reshape(first_emb, (1, self.embedding_dim, 1, t))
        rest_4d = reshape(rest_emb, (1, self.embedding_dim, 1, t))
        quantized = add(
            reshape(self.rvq_first_proj(first_4d), (1, self.codebook_dim, t)),
            reshape(self.rvq_rest_proj(rest_4d), (1, self.codebook_dim, t)),
        )
        conv_in = concat((pre_conv_cache, quantized), dim=2)
        next_cache = Slice(2, t, t + self.hist)(conv_in)
        hidden = reshape(
            self.pre_conv(reshape(conv_in, (1, self.codebook_dim, 1, t + self.hist))),
            (1, self.latent_dim, t),
        )
        return transpose(hidden, (0, 2, 1)), next_cache


class StreamingPreTransformerInput(nn.Model):
    """Input linear projection ``latent_dim -> hidden_size`` for ``pre_transformer``."""

    def __init__(self, cfg: Qwen3TTSTokenizerDecoderCraftConfig, *, head_bits: int) -> None:
        self.input_proj = qwen3_linear(cfg.latent_dim, cfg.hidden_size, bias=True, bits=head_bits)
        self.set_checkpoint_bindings(
            {
                "input_proj.weight": CheckpointBinding("decoder.pre_transformer.input_proj.weight", absolute=True),
                "input_proj.bias": CheckpointBinding("decoder.pre_transformer.input_proj.bias", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, hidden: Tensor) -> Tensor:
        return self.input_proj(hidden)


class StreamingPreTransformerLayer(nn.Model):
    """Sliding-window causal transformer layer with LayerScale matching ``pre_transformer.layers.{i}``."""

    def __init__(
        self,
        cfg: Qwen3TTSTokenizerDecoderCraftConfig,
        *,
        chunk_size: int,
        attention_bits: int,
        ffn_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
    ) -> None:
        self.chunk_size = chunk_size
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.groups = self.num_heads // self.num_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.cos_table = cos_table
        self.sin_table = sin_table

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        bias = cfg.attention_bias

        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.q_proj = qwen3_linear(cfg.hidden_size, q_dim, bias=bias, bits=attention_bits)
        self.k_proj = qwen3_linear(cfg.hidden_size, kv_dim, bias=bias, bits=attention_bits)
        self.v_proj = qwen3_linear(cfg.hidden_size, kv_dim, bias=bias, bits=attention_bits)
        self.o_proj = qwen3_linear(q_dim, cfg.hidden_size, bias=bias, bits=attention_bits)
        self.rope = RoPE()
        self.k_cache = nn.KVCache(axis=2, need_align=True, write_back=True, max_attention_length=cfg.sliding_window)
        self.v_cache = nn.KVCache(axis=2, need_align=True, write_back=True, max_attention_length=cfg.sliding_window)
        self.attn_scale = nn.Parameter((1, 1, cfg.hidden_size))
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Qwen3SwiGLUMLP(cfg.hidden_size, cfg.intermediate_size, ffn_bits=ffn_bits)
        self.mlp_scale = nn.Parameter((1, 1, cfg.hidden_size))

        self.set_checkpoint_bindings(
            {
                "attn_scale": CheckpointBinding(
                    "self_attn_layer_scale.scale",
                    (TensorTransform("reshape", (1, 1, cfg.hidden_size)),),
                ),
                "mlp_scale": CheckpointBinding(
                    "mlp_layer_scale.scale",
                    (TensorTransform("reshape", (1, 1, cfg.hidden_size)),),
                ),
                "q_proj.weight": CheckpointBinding("self_attn.q_proj.weight"),
                "k_proj.weight": CheckpointBinding("self_attn.k_proj.weight"),
                "v_proj.weight": CheckpointBinding("self_attn.v_proj.weight"),
                "o_proj.weight": CheckpointBinding("self_attn.o_proj.weight"),
                **(
                    {
                        f"{p}.bias": CheckpointBinding(f"self_attn.{p}.bias")
                        for p in ("q_proj", "k_proj", "v_proj", "o_proj")
                    }
                    if bias
                    else {}
                ),
            }
        )

    @component
    def forward(
        self,
        hidden: Tensor,
        attention_mask: Tensor,
        ports: CachePorts[Tensor],
        shared: SharedPorts[Tensor],
    ) -> Tensor:
        seq = self.chunk_size
        normed = self.input_layernorm(hidden)
        q = transpose(reshape(self.q_proj(normed), (1, seq, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        k = transpose(reshape(self.k_proj(normed), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        v = transpose(reshape(self.v_proj(normed), (1, seq, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))

        cos = reshape(DynamicSlice(seq, 0)(self.cos_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        sin_v = reshape(DynamicSlice(seq, 0)(self.sin_table.value(), shared.valid), (1, 1, seq, self.head_dim))
        q = self.rope(q, cos, sin_v)
        k = self.rope(k, cos, sin_v)

        keys = self.k_cache(k, ports.key, valid_length=shared.valid, current_length=shared.current)
        values = self.v_cache(v, ports.value, valid_length=shared.valid, current_length=shared.current)
        scores = masked_add(
            group_matmul(mul(q, self.scale), transpose(keys, (0, 1, 3, 2)), self.groups), attention_mask
        )
        attn = group_matmul(softmax(scores, dim=-1), values, self.groups)
        attn_out = self.o_proj(reshape(transpose(attn, (0, 2, 1, 3)), (1, seq, self.num_heads * self.head_dim)))

        h = add(hidden, mul(attn_out, self.attn_scale.value()))
        ffn_out = self.mlp.forward(self.post_attention_layernorm(h))
        return add(h, mul(ffn_out, self.mlp_scale.value()))


class StreamingUpsampleStage(nn.Model):
    """Streaming TransConv1d + ConvNeXt block updating one 6-frame ``upsample_cache``."""

    def __init__(
        self,
        cfg: Qwen3TTSTokenizerDecoderCraftConfig,
        *,
        stage_idx: int,
        in_frames: int,
        factor: int,
        head_bits: int,
    ) -> None:
        d = cfg.latent_dim
        self.d = d
        self.hist = cfg.convnext_history
        self.in_frames = in_frames
        self.factor = factor
        self.out_frames = in_frames * factor
        self.apply_norm = stage_idx == 0

        bindings: dict[str, CheckpointBinding] = {}
        if self.apply_norm:
            self.final_norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
            self.output_proj = qwen3_linear(cfg.hidden_size, d, bias=True, bits=head_bits)
            bindings["final_norm.weight"] = CheckpointBinding("decoder.pre_transformer.norm.weight", absolute=True)
            bindings["output_proj.weight"] = CheckpointBinding(
                "decoder.pre_transformer.output_proj.weight", absolute=True
            )
            bindings["output_proj.bias"] = CheckpointBinding("decoder.pre_transformer.output_proj.bias", absolute=True)

        self.trans_conv = nn.Conv2d(
            d, d * factor, (1, 1), bias=True, precision=_DECODER_INT8 if head_bits == 8 else None
        )
        self.dw_conv = nn.Conv2d(d, d, (1, 7), padding=(0, 0), groups=d, bias=True, precision=None)
        self.norm = nn.LayerNorm(d, eps=1e-6)
        self.pwconv1 = qwen3_linear(d, 4 * d, bias=True, bits=head_bits)
        self.pwconv2 = qwen3_linear(4 * d, d, bias=True, bits=head_bits)
        self.gamma = nn.Parameter((1, 1, d))

        up_prefix = f"decoder.upsample.{stage_idx}"
        bindings.update(
            {
                "trans_conv.weight": CheckpointBinding(
                    f"{up_prefix}.0.conv.weight",
                    polyphase_conv_transpose1d_transforms(d, d, factor, factor),
                    absolute=True,
                ),
                "trans_conv.bias": CheckpointBinding(
                    f"{up_prefix}.0.conv.bias",
                    polyphase_bias_transforms(d, factor),
                    absolute=True,
                ),
                "dw_conv.weight": CheckpointBinding(
                    f"{up_prefix}.1.dwconv.conv.weight",
                    (TensorTransform("reshape", (d, 1, 1, 7)),),
                    absolute=True,
                ),
                "dw_conv.bias": CheckpointBinding(f"{up_prefix}.1.dwconv.conv.bias", absolute=True),
                "norm.weight": CheckpointBinding(f"{up_prefix}.1.norm.weight", absolute=True),
                "norm.bias": CheckpointBinding(f"{up_prefix}.1.norm.bias", absolute=True),
                "pwconv1.weight": CheckpointBinding(f"{up_prefix}.1.pwconv1.weight", absolute=True),
                "pwconv1.bias": CheckpointBinding(f"{up_prefix}.1.pwconv1.bias", absolute=True),
                "pwconv2.weight": CheckpointBinding(f"{up_prefix}.1.pwconv2.weight", absolute=True),
                "pwconv2.bias": CheckpointBinding(f"{up_prefix}.1.pwconv2.bias", absolute=True),
                "gamma": CheckpointBinding(
                    f"{up_prefix}.1.gamma",
                    (TensorTransform("reshape", (1, 1, d)),),
                    absolute=True,
                ),
            }
        )
        self.set_checkpoint_bindings(bindings)

    @component(checkpoint="")
    def forward(self, hidden: Tensor, upsample_cache: Tensor) -> tuple[Tensor, Tensor]:
        x = hidden
        if self.apply_norm:
            x = transpose(self.output_proj(self.final_norm(x)), (0, 2, 1))
        x = unpack_polyphase_conv1d(
            self.trans_conv(reshape(x, (1, self.d, 1, self.in_frames))),
            batch=1,
            out_channels=self.d,
            conv_len=self.in_frames,
            stride=self.factor,
        )
        dw_in = concat((upsample_cache, x), dim=2)
        next_cache = Slice(2, self.out_frames, self.out_frames + self.hist)(dw_in)
        dw = reshape(
            self.dw_conv(reshape(dw_in, (1, self.d, 1, self.out_frames + self.hist))),
            (1, self.d, self.out_frames),
        )
        dw_t = self.norm(transpose(dw, (0, 2, 1)))
        pw = self.pwconv2(gelu(self.pwconv1(dw_t)))
        out = add(x, transpose(mul(pw, self.gamma.value()), (0, 2, 1)))
        return out, next_cache


class StreamingTokenizerDecoderModel(nn.Module):
    """Full Qwen3-TTS 12Hz streaming tokenizer decoder ``@program``."""

    def __init__(
        self,
        cfg: Qwen3TTSTokenizerDecoderCraftConfig,
        *,
        chunk_size: int,
        attention_bits: int = 8,
        ffn_bits: int = 8,
        head_bits: int = 8,
    ) -> None:
        if len(cfg.upsampling_ratios) != 2:
            raise ValueError("Streaming tokenizer decoder requires two upsampling stages")
        rope_len = cfg.max_position_embeddings + chunk_size - 1
        cos_table = DerivedConstant(
            f"qwen3_tts.tok_dec.cos.c{rope_len}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (rope_len, cfg.head_dim),
            "float16",
            Qwen3RopeTable(rope_len, cfg.head_dim, cfg.rope_theta, False),
        )
        sin_table = DerivedConstant(
            f"qwen3_tts.tok_dec.sin.c{rope_len}.d{cfg.head_dim}.t{cfg.rope_theta}",
            (rope_len, cfg.head_dim),
            "float16",
            Qwen3RopeTable(rope_len, cfg.head_dim, cfg.rope_theta, True),
        )
        self.entry = StreamingRVQEntry(cfg, chunk_size=chunk_size, head_bits=head_bits)
        self.proj_in = StreamingPreTransformerInput(cfg, head_bits=head_bits)
        self.layers = nn.ModuleList(
            (
                StreamingPreTransformerLayer(
                    cfg,
                    chunk_size=chunk_size,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    cos_table=cos_table,
                    sin_table=sin_table,
                )
                for _ in range(cfg.num_hidden_layers)
            ),
            checkpoint="decoder.pre_transformer.layers",
        )
        f0 = chunk_size
        self.upsample_0 = StreamingUpsampleStage(
            cfg, stage_idx=0, in_frames=f0, factor=cfg.upsampling_ratios[0], head_bits=head_bits
        )
        f1 = f0 * cfg.upsampling_ratios[0]
        self.upsample_1 = StreamingUpsampleStage(
            cfg, stage_idx=1, in_frames=f1, factor=cfg.upsampling_ratios[1], head_bits=head_bits
        )

    @program
    def forward(
        self,
        code_embeds: Tensor,
        attention_mask: Tensor,
        pre_conv_cache: Tensor,
        upsample_cache_0: Tensor,
        upsample_cache_1: Tensor,
        caches: tuple[CachePorts[Tensor], ...],
        shared: SharedPorts[Tensor],
    ) -> dict[str, Tensor]:
        hidden, next_pre_conv = self.entry(code_embeds, pre_conv_cache)
        hidden = self.proj_in(hidden)
        for layer, cache in zip(self.layers, caches, strict=True):
            hidden = layer(hidden, attention_mask, cache, shared)
        hidden, next_u0 = self.upsample_0(hidden, upsample_cache_0)
        hidden, next_u1 = self.upsample_1(hidden, upsample_cache_1)
        return {
            "hidden_states": hidden,
            "next_pre_conv_cache": next_pre_conv,
            "next_upsample_cache_0": next_u0,
            "next_upsample_cache_1": next_u1,
        }


def define_qwen3_tts_tokenizer_decoder(
    cfg: Qwen3TTSTokenizerDecoderCraftConfig,
    *,
    chunk_size: int = 16,
    cache_capacity: int = 2048,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
) -> ProgramDefinition:
    """Trace streaming Qwen3-TTS tokenizer decoder into a ``ProgramDefinition``."""
    model = StreamingTokenizerDecoderModel(
        cfg,
        chunk_size=chunk_size,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
    )
    attn_width = ceil((cfg.sliding_window + chunk_size - 1) / 16) * 16
    kv_shape = (1, cfg.num_key_value_heads, cache_capacity, cfg.head_dim)
    caches = tuple(kv_cache_ports(kv_shape, cache_hmfp=False) for _ in range(cfg.num_hidden_layers))
    shared = shared_length_ports()
    return define(
        model,
        tir.TensorSpec((cfg.num_quantizers, chunk_size, cfg.embedding_dim)),
        tir.TensorSpec((1, 1, chunk_size, attn_width)),
        tir.TensorSpec((1, cfg.codebook_dim, cfg.pre_conv_history)),
        tir.TensorSpec((1, cfg.latent_dim, cfg.convnext_history)),
        tir.TensorSpec((1, cfg.latent_dim, cfg.convnext_history)),
        caches,
        shared,
    )


def build_qwen3_tts_tokenizer_decoder_spec(
    cfg: Qwen3TTSTokenizerDecoderCraftConfig,
    *,
    graph_name: str,
    chunk_size: int = 16,
    cache_capacity: int = 2048,
    attention_bits: int = 8,
    ffn_bits: int = 8,
    head_bits: int = 8,
) -> CraftGraphSpec:
    """Build ``CraftGraphSpec`` for streaming ``tokenizer_decoder``."""
    defn = define_qwen3_tts_tokenizer_decoder(
        cfg,
        chunk_size=chunk_size,
        cache_capacity=cache_capacity,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        head_bits=head_bits,
    )
    attn_width = ceil((cfg.sliding_window + chunk_size - 1) / 16) * 16
    out_frames = chunk_size * cfg.feature_upsample
    return CraftGraphSpec(
        component="tokenizer_decoder",
        bucket=chunk_size,
        name=graph_name,
        weight_group="tokenizer_decoder",
        program=defn.program,
        registry=defn.weight_registry,
        compile_options=default_cpp_v2_build_options(flash_attention=0),
        inputs={
            "code_embeds": tir.TensorSpec((cfg.num_quantizers, chunk_size, cfg.embedding_dim)),
            "attention_mask": tir.TensorSpec((1, 1, chunk_size, attn_width)),
            "pre_conv_cache": tir.TensorSpec((1, cfg.codebook_dim, cfg.pre_conv_history)),
            "upsample_cache_0": tir.TensorSpec((1, cfg.latent_dim, cfg.convnext_history)),
            "upsample_cache_1": tir.TensorSpec((1, cfg.latent_dim, cfg.convnext_history)),
            "valid_length": tir.TensorSpec((1,), "int32"),
            "current_length": tir.TensorSpec((1,), "int32"),
        },
        outputs={
            "hidden_states": tir.TensorSpec((1, cfg.latent_dim, out_frames)),
            "next_pre_conv_cache": tir.TensorSpec((1, cfg.codebook_dim, cfg.pre_conv_history)),
            "next_upsample_cache_0": tir.TensorSpec((1, cfg.latent_dim, cfg.convnext_history)),
            "next_upsample_cache_1": tir.TensorSpec((1, cfg.latent_dim, cfg.convnext_history)),
        },
    )


class _VocoderCausalConv1d(nn.Module):
    """Causal Conv1d with one column per dilation phase on the INT8 path."""

    def __init__(
        self, in_c: int, out_c: int, kernel_size: int, *, dilation: int = 1, precision: QuantizationPolicy | None = None
    ) -> None:
        self.in_c = in_c
        self.out_c = out_c
        self.pad_len = (kernel_size - 1) * dilation
        self.phases = dilation if precision is not None else 1
        self.kernel = (kernel_size, 1) if self.phases > 1 else (1, kernel_size)
        self.conv = nn.Conv2d(
            in_c, out_c, self.kernel, dilation=(1, dilation // self.phases), bias=True, precision=precision
        )
        self.set_checkpoint_bindings(
            {
                "conv.weight": CheckpointBinding(
                    "conv.weight", (TensorTransform("reshape", (out_c, in_c, *self.kernel)),)
                ),
                "conv.bias": CheckpointBinding("conv.bias"),
            }
        )

    def forward(self, x: Tensor, frames: int) -> Tensor:
        if self.phases > 1:
            # Complete the last phase row in the causal pad. No valid sample reads its right-hand zeros.
            right = -frames % self.phases
            rows = (frames + self.pad_len + right) // self.phases
            padded = pad(x, (self.pad_len, right))
            out = self.conv(reshape(padded, (1, self.in_c, rows, self.phases)))
            out = reshape(out, (1, self.out_c, frames + right))
            return Slice(2, 0, frames)(out) if right else out
        padded = pad(x, (self.pad_len, 0)) if self.pad_len > 0 else x
        out = self.conv(reshape(padded, (1, self.in_c, 1, frames + self.pad_len)))
        return reshape(out, (1, self.out_c, frames))

    def forward_stateful(self, x: Tensor, state: Tensor, frames: int) -> tuple[Tensor, Tensor]:
        conv_in = concat((state, x), dim=2)
        next_state = Slice(2, frames, frames + self.pad_len)(conv_in)
        out = self.conv(reshape(conv_in, (1, self.in_c, 1, frames + self.pad_len)))
        return reshape(out, (1, self.out_c, frames)), next_state


class _VocoderResUnit(nn.Module):
    def __init__(self, channels: int, *, dilation: int, frames: int, precision: QuantizationPolicy | None) -> None:
        self.frames = frames
        self.act1 = _SnakeBeta(channels)
        self.conv1 = _VocoderCausalConv1d(channels, channels, 7, dilation=dilation, precision=precision)
        self.act2 = _SnakeBeta(channels)
        self.conv2 = _VocoderCausalConv1d(channels, channels, 1, precision=precision)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(self.act1(x), self.frames)
        h = self.conv2(self.act2(h), self.frames)
        return add(x, h)

    def forward_stateful(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        h, next_state = self.conv1.forward_stateful(self.act1(x), state, self.frames)
        h = self.conv2(self.act2(h), self.frames)
        return add(x, h), next_state


class VocoderEntry(nn.Model):
    def __init__(
        self, latent_dim: int, decoder_dim: int, frames: int, *, precision: QuantizationPolicy | None = None
    ) -> None:
        self.frames = frames
        self.conv = _VocoderCausalConv1d(latent_dim, decoder_dim, 7, precision=precision)
        self.set_checkpoint_bindings(
            {
                "conv.conv.weight": CheckpointBinding(
                    "conv.weight",
                    (TensorTransform("reshape", (decoder_dim, latent_dim, 1, 7)),),
                ),
                "conv.conv.bias": CheckpointBinding("conv.bias"),
            }
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.conv(hidden, self.frames)


def _snake_channel_transforms(channels: int, extra_channels: int) -> tuple[TensorTransform, ...]:
    if not extra_channels:
        return ()
    # Reuse a valid denominator. SnakeBeta divides by beta even when the input is zero.
    return (TensorTransform.take(axis=1, indices=tuple(range(channels)) + (0,) * extra_channels),)


class VocoderUpsampleBlock(nn.Model):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        *,
        rate: int,
        in_frames: int,
        precision: QuantizationPolicy | None = None,
        extra_channels: int = 0,
    ) -> None:
        self.in_dim = in_dim
        self.out_dim = out_dim + extra_channels
        self.rate = rate
        self.in_frames = in_frames
        self.out_frames = in_frames * rate

        self.act = _SnakeBeta(in_dim)
        self.up = nn.Conv2d(
            in_dim, self.out_dim * rate, (1, 2), stride=(1, 1), padding=(0, 0), bias=True, precision=precision
        )
        self.res1 = _VocoderResUnit(self.out_dim, dilation=1, frames=self.out_frames, precision=precision)
        self.res2 = _VocoderResUnit(self.out_dim, dilation=3, frames=self.out_frames, precision=precision)
        self.res3 = _VocoderResUnit(self.out_dim, dilation=9, frames=self.out_frames, precision=precision)

        up_pad = bias_pad = filter_pad = ()
        if extra_channels:
            up_pad = (TensorTransform.pad(axis=0, after=extra_channels * rate),)
            bias_pad = (TensorTransform.pad(axis=0, after=extra_channels),)
            filter_pad = (TensorTransform.pad(axis=1, after=extra_channels), *bias_pad)
        snake = _snake_channel_transforms(out_dim, extra_channels)
        bindings = {
            "act.alpha_exp": CheckpointBinding("block.0.snake_alpha_exp"),
            "act.beta_safe": CheckpointBinding("block.0.snake_beta_safe"),
            "up.weight": CheckpointBinding(
                "block.1.conv.weight",
                polyphase_conv_transpose1d_transforms(in_dim, out_dim, 2 * rate, rate) + up_pad,
            ),
            "up.bias": CheckpointBinding("block.1.conv.bias", polyphase_bias_transforms(out_dim, rate) + up_pad),
        }
        for res_idx, unit in enumerate((self.res1, self.res2, self.res3), start=1):
            attr = f"res{res_idx}"
            source = f"block.{res_idx + 1}"
            for act in ("act1", "act2"):
                bindings[f"{attr}.{act}.alpha_exp"] = CheckpointBinding(f"{source}.{act}.snake_alpha_exp", snake)
                bindings[f"{attr}.{act}.beta_safe"] = CheckpointBinding(f"{source}.{act}.snake_beta_safe", snake)
            for name, conv in (("conv1", unit.conv1), ("conv2", unit.conv2)):
                shape = (out_dim, out_dim, *conv.kernel)
                bindings[f"{attr}.{name}.conv.weight"] = CheckpointBinding(
                    f"{source}.{name}.conv.weight", (TensorTransform("reshape", shape), *filter_pad)
                )
                bindings[f"{attr}.{name}.conv.bias"] = CheckpointBinding(f"{source}.{name}.conv.bias", bias_pad)
        self.set_checkpoint_bindings(bindings)

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(x)
        padded = pad(reshape(h, (1, self.in_dim, 1, self.in_frames)), (1, 0))
        h = unpack_polyphase_conv1d(
            self.up(padded),
            batch=1,
            out_channels=self.out_dim,
            conv_len=self.in_frames,
            stride=self.rate,
        )
        return self.res3(self.res2(self.res1(h)))


class VocoderExit(nn.Model):
    def __init__(
        self,
        out_dim: int,
        *,
        final_idx: int,
        frames: int,
        precision: QuantizationPolicy | None = None,
        extra_channels: int = 0,
    ) -> None:
        self.frames = frames
        self.act = _SnakeBeta(out_dim + extra_channels)
        self.conv = _VocoderCausalConv1d(out_dim + extra_channels, 1, 7, precision=precision)
        snake = _snake_channel_transforms(out_dim, extra_channels)
        taps = (TensorTransform("reshape", (1, out_dim, 1, 7)),)
        if extra_channels:
            taps += (TensorTransform.pad(axis=1, after=extra_channels),)
        self.set_checkpoint_bindings(
            {
                "act.alpha_exp": CheckpointBinding(
                    f"decoder.decoder.{final_idx - 1}.snake_alpha_exp", snake, absolute=True
                ),
                "act.beta_safe": CheckpointBinding(
                    f"decoder.decoder.{final_idx - 1}.snake_beta_safe", snake, absolute=True
                ),
                "conv.conv.weight": CheckpointBinding(
                    f"decoder.decoder.{final_idx}.conv.weight",
                    taps,
                    absolute=True,
                ),
                "conv.conv.bias": CheckpointBinding(f"decoder.decoder.{final_idx}.conv.bias", absolute=True),
            }
        )

    def forward(self, x: Tensor) -> Tensor:
        return clip(self.conv(self.act(x), self.frames), -1.0, 1.0)


def build_qwen3_tts_tokenizer_postprocessor(
    cfg: Qwen3TTSTokenizerDecoderCraftConfig,
    *,
    input_sequence_length: int = 96,
    graph_name: str = "qwen3_tts_tokenizer_decoder_postprocessor_96",
    head_bits: int = 8,
) -> ComponentGraph:
    """Build stateless vocoder Craft graph for ``tokenizer_decoder_postprocessor``."""
    out_samples = input_sequence_length * cfg.waveform_upsample
    inputs = {"hidden_states": tir.TensorSpec((1, cfg.latent_dim, input_sequence_length))}
    outputs = {"wav": tir.TensorSpec((1, 1, out_samples))}

    builder = GraphBuilder(8)
    graph = tir.GraphBuilder(inputs)
    (h,) = graph.inputs
    frames = input_sequence_length

    # Keep A16 across the residual paths. W8A8 loses the BF16 waveform improvement.
    precision = _DECODER_INT8 if head_bits == 8 else None
    entry = VocoderEntry(cfg.latent_dim, cfg.decoder_dim, frames, precision=precision)
    h = graph.call(builder.stage(entry, prefix="decoder.decoder.0"), h)
    out_dim = cfg.decoder_dim
    extra_channels = 0
    for idx, rate in enumerate(cfg.upsample_rates):
        in_dim = cfg.decoder_dim // (2**idx)
        out_dim = cfg.decoder_dim // (2 ** (idx + 1))
        if precision is not None and idx == len(cfg.upsample_rates) - 1:
            # Align at the last upsampler to avoid seven separate 96-to-128 activation conversions.
            extra_channels = -out_dim % 64
        block = builder.stage(
            VocoderUpsampleBlock(
                in_dim, out_dim, rate=rate, in_frames=frames, precision=precision, extra_channels=extra_channels
            ),
            prefix=f"decoder.decoder.{idx + 1}",
        )
        h = graph.call(block, h)
        frames *= rate

    assert frames == out_samples
    final_idx = len(cfg.upsample_rates) + 2
    exit_stage = VocoderExit(
        out_dim, final_idx=final_idx, frames=frames, precision=precision, extra_channels=extra_channels
    )
    wav = graph.call(builder.stage(exit_stage, prefix=""), h)
    return builder.finish(
        graph_name,
        "tokenizer_decoder_postprocessor",
        graph.build({"wav": wav}),
        inputs,
        outputs,
    )


class StatefulVocoderEntry(VocoderEntry):
    def forward(self, hidden: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        return self.conv.forward_stateful(hidden, state, self.frames)


class StatefulVocoderUpsampleBlock(VocoderUpsampleBlock):
    def forward(
        self,
        x: Tensor,
        up_state: Tensor,
        res1_state: Tensor,
        res2_state: Tensor,
        res3_state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        h = self.act(x)
        up_in = concat((up_state, h), dim=2)
        next_up = Slice(2, self.in_frames, self.in_frames + 1)(up_in)
        h = unpack_polyphase_conv1d(
            self.up(reshape(up_in, (1, self.in_dim, 1, self.in_frames + 1))),
            batch=1,
            out_channels=self.out_dim,
            conv_len=self.in_frames,
            stride=self.rate,
        )
        h, next_r1 = self.res1.forward_stateful(h, res1_state)
        h, next_r2 = self.res2.forward_stateful(h, res2_state)
        h, next_r3 = self.res3.forward_stateful(h, res3_state)
        return h, next_up, next_r1, next_r2, next_r3


class StatefulVocoderExit(VocoderExit):
    def forward(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        h, next_state = self.conv.forward_stateful(self.act(x), state, self.frames)
        return clip(h, -1.0, 1.0), next_state


def build_qwen3_tts_tokenizer_postprocessor_stateful(
    cfg: Qwen3TTSTokenizerDecoderCraftConfig,
    *,
    input_sequence_length: int = 64,
    graph_name: str = "qwen3_tts_tokenizer_decoder_postprocessor_stateful_64",
) -> ComponentGraph:
    """Build stateful causal-conv-cache vocoder Craft graph for ``tokenizer_decoder_postprocessor``."""
    out_samples = input_sequence_length * cfg.waveform_upsample
    state_shapes: list[tuple[int, int, int]] = [(1, cfg.latent_dim, 6)]
    out_dim = cfg.decoder_dim
    for idx, rate in enumerate(cfg.upsample_rates):
        in_dim = cfg.decoder_dim // (2**idx)
        out_dim = cfg.decoder_dim // (2 ** (idx + 1))
        state_shapes.extend(
            [
                (1, in_dim, 1),
                (1, out_dim, 6),
                (1, out_dim, 18),
                (1, out_dim, 54),
            ]
        )
    state_shapes.append((1, out_dim, 6))

    inputs: dict[str, tir.TensorSpec] = {"hidden_states": tir.TensorSpec((1, cfg.latent_dim, input_sequence_length))}
    outputs: dict[str, tir.TensorSpec] = {"wav": tir.TensorSpec((1, 1, out_samples))}
    for i, sh in enumerate(state_shapes):
        inputs[f"state_{i}"] = tir.TensorSpec(sh)
        outputs[f"next_state_{i}"] = tir.TensorSpec(sh)

    builder = GraphBuilder(8)
    graph = tir.GraphBuilder(inputs)
    h = graph.inputs[0]
    in_states = list(graph.inputs[1:])
    next_states: list[Tensor] = []
    frames = input_sequence_length

    h, ns = graph.call(
        builder.stage(StatefulVocoderEntry(cfg.latent_dim, cfg.decoder_dim, frames), prefix="decoder.decoder.0"),
        h,
        in_states[0],
    )
    next_states.append(ns)
    cursor = 1
    out_dim = cfg.decoder_dim
    for idx, rate in enumerate(cfg.upsample_rates):
        in_dim = cfg.decoder_dim // (2**idx)
        out_dim = cfg.decoder_dim // (2 ** (idx + 1))
        block = builder.stage(
            StatefulVocoderUpsampleBlock(in_dim, out_dim, rate=rate, in_frames=frames),
            prefix=f"decoder.decoder.{idx + 1}",
        )
        h, n_up, n_r1, n_r2, n_r3 = graph.call(
            block,
            h,
            in_states[cursor],
            in_states[cursor + 1],
            in_states[cursor + 2],
            in_states[cursor + 3],
        )
        next_states.extend([n_up, n_r1, n_r2, n_r3])
        cursor += 4
        frames *= rate

    assert frames == out_samples
    final_idx = len(cfg.upsample_rates) + 2
    wav, ns_exit = graph.call(
        builder.stage(StatefulVocoderExit(out_dim, final_idx=final_idx, frames=frames), prefix=""),
        h,
        in_states[cursor],
    )
    next_states.append(ns_exit)

    out_map: dict[str, Tensor] = {"wav": wav}
    for i, ns in enumerate(next_states):
        out_map[f"next_state_{i}"] = ns
    return builder.finish(
        graph_name,
        "tokenizer_decoder_postprocessor",
        graph.build(out_map),
        inputs,
        outputs,
    )
