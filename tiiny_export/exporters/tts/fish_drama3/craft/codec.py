"""Streaming Drama 3 codec with shared attention, convolution, DAC and RVQ blocks."""

from __future__ import annotations

import math
from math import prod

from tiiny_craft import (
    CheckpointBinding,
    DerivedConstant,
    DynamicSlice,
    RoPE,
    Slice,
    SnakeBeta,
    Tensor,
    TensorTransform,
    add,
    argmax,
    concat,
    full,
    gelu,
    masked_add,
    matmul,
    minimum,
    mul,
    nn,
    reshape,
    silu,
    softmax,
    sub,
    tanh,
    transpose,
)
from tiiny_craft.weights.policy import ActivationQuantization, QuantizationPolicy, WeightQuantization
from tiiny_export.exporters.common.craft import CachePorts
from tiiny_export.exporters.common.craft.graph import (
    polyphase_bias_transforms,
    polyphase_conv_transpose1d_transforms,
    unpack_polyphase_conv1d,
)

from ..specs import (
    CODEC_CHUNK_SIZE,
    CODEC_DIM,
    CODEC_ENCODER_CHUNK_SIZE,
    CODEC_ENCODER_MAX_POSITIONS,
    CODEC_HEAD_DIM,
    CODEC_HEADS,
    CODEC_LAYERS,
    CODEC_MAX_POSITIONS,
    CODEC_WINDOW,
    CONVNEXT_HISTORY,
    DAC_ENCODER_LAYERS,
    DAC_ENCODER_WINDOW,
    DAC_FRAMES_PER_CODE,
    NUM_CODEBOOKS,
    RESIDUAL_CODEBOOK_SIZE,
    SEMANTIC_CODEBOOK_SIZE,
)
from .weights import CodecRopeTable, wqkv_rotary_transform


def _linear(in_features: int, out_features: int, *, bits: int, act_bits: int) -> nn.Linear:
    precision = QuantizationPolicy(activations=ActivationQuantization(bits=act_bits))
    return nn.Linear(in_features, out_features, bias=False, bits=bits, precision=precision)


class FeedForward(nn.Module):
    def __init__(self, dim: int, intermediate_size: int, *, ffn_bits: int, act_bits: int) -> None:
        self.w1 = _linear(dim, intermediate_size, bits=ffn_bits, act_bits=act_bits)
        self.w3 = _linear(dim, intermediate_size, bits=ffn_bits, act_bits=act_bits)
        self.w2 = _linear(intermediate_size, dim, bits=ffn_bits, act_bits=act_bits)

    def forward(self, hidden: Tensor) -> Tensor:
        return self.w2(mul(silu(self.w1(hidden)), self.w3(hidden)))


class StreamingPreTransformerLayer(nn.Model):
    """Causal sliding attention and LayerScale shared by the three codec Transformer stacks."""

    def __init__(
        self,
        *,
        chunk_size: int,
        attention_bits: int,
        ffn_bits: int,
        act_bits: int,
        cos_table: DerivedConstant,
        sin_table: DerivedConstant,
        window: int = CODEC_WINDOW,
    ) -> None:
        self.tokens = chunk_size
        self.n_head = self.n_local_heads = CODEC_HEADS
        self.head_dim = CODEC_HEAD_DIM
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.cos_table = cos_table
        self.sin_table = sin_table
        d = CODEC_DIM
        self.attention_norm = nn.RMSNorm(d, eps=1e-5)
        self.wqkv = _linear(d, 3 * d, bits=attention_bits, act_bits=act_bits)
        self.wo = _linear(d, d, bits=attention_bits, act_bits=act_bits)
        self.slice_qk = Slice(2, 0, 2 * self.n_head)
        self.slice_v = Slice(2, 2 * self.n_head, 3 * self.n_head)
        self.rope_window = DynamicSlice(chunk_size, 0)
        self.rope = RoPE()
        self.rotated_q = Slice(1, 0, self.n_head)
        self.rotated_k = Slice(1, self.n_head, 2 * self.n_head)
        self.k_cache = nn.KVCache(axis=2, need_align=True, write_back=True, max_attention_length=window)
        self.v_cache = nn.KVCache(axis=2, need_align=True, write_back=True, max_attention_length=window)
        self.attn_scale = nn.Parameter((1, 1, d))
        self.ffn_norm = nn.RMSNorm(d, eps=1e-5)
        self.feed_forward = FeedForward(d, 3072, ffn_bits=ffn_bits, act_bits=act_bits)
        self.ffn_scale = nn.Parameter((1, 1, d))
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        proj = wqkv_rotary_transform(self.n_head, self.n_local_heads, self.head_dim)
        scale = (TensorTransform("reshape", (1, 1, CODEC_DIM)),)
        self.set_checkpoint_bindings(
            {
                "wqkv.weight": CheckpointBinding("attention.wqkv.weight", (proj,)),
                "wo.weight": CheckpointBinding("attention.wo.weight"),
                "attn_scale": CheckpointBinding("attention_layer_scale.gamma", scale),
                "ffn_scale": CheckpointBinding("ffn_layer_scale.gamma", scale),
            }
        )

    def _project_qkv(self, hidden: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        heads, kv = self.n_head, self.n_local_heads
        packed = reshape(self.wqkv(hidden), (1, self.tokens, heads + 2 * kv, self.head_dim))
        # Without Q/K norms the packed Q and K heads can go through RoPE together.
        qk = transpose(self.slice_qk(packed), (0, 2, 1, 3))
        v = transpose(self.slice_v(packed), (0, 2, 1, 3))
        cos = reshape(self.rope_window(self.cos_table.value(), valid), (1, 1, self.tokens, self.head_dim))
        sin = reshape(self.rope_window(self.sin_table.value(), valid), (1, 1, self.tokens, self.head_dim))
        rotated = self.rope(qk, cos, sin)
        return self.rotated_q(rotated), self.rotated_k(rotated), v

    def forward(
        self, hidden: Tensor, attention_mask: Tensor, valid: Tensor, current: Tensor, ports: CachePorts[Tensor]
    ) -> Tensor:
        # valid is the absolute frame position. The native cache compacts its physical storage.
        q, k, v = self._project_qkv(self.attention_norm(hidden), valid)
        keys = self.k_cache(k, ports.key, valid_length=valid, current_length=current)
        values = self.v_cache(v, ports.value, valid_length=valid, current_length=current)
        scores = masked_add(matmul(mul(q, self.scale), transpose(keys, (0, 1, 3, 2))), attention_mask)
        attn = matmul(softmax(scores, dim=-1), values)
        attn_out = self.wo(reshape(transpose(attn, (0, 2, 1, 3)), (1, self.tokens, CODEC_DIM)))
        h = add(hidden, mul(attn_out, self.attn_scale.value()))
        ffn_out = self.feed_forward.forward(self.ffn_norm(h))
        return add(h, mul(ffn_out, self.ffn_scale.value()))


class StreamingConvNeXt(nn.Model):
    """The encoder and decoder use identical causal ConvNeXt blocks after resampling."""

    def __init__(self, out_frames: int, precision: QuantizationPolicy) -> None:
        self.d = d = CODEC_DIM
        self.hist = CONVNEXT_HISTORY
        self.out_frames = out_frames
        # Each depthwise group has only one input channel, below the SSFP group width.
        self.dw_conv = nn.Conv2d(d, d, (1, 7), padding=(0, 0), groups=d, bias=True, precision=None)
        self.history_slice = Slice(2, self.out_frames, self.out_frames + self.hist)
        self.norm = nn.LayerNorm(d, eps=1e-6)
        self.pwconv1 = nn.Linear(d, 4 * d, bias=True, precision=precision)
        self.pwconv2 = nn.Linear(4 * d, d, bias=True, precision=precision)
        self.gamma = nn.Parameter((1, 1, d))

    def _convnext_bindings(self, prefix: str) -> dict[str, CheckpointBinding]:
        d = self.d
        return {
            "dw_conv.weight": CheckpointBinding(
                f"{prefix}.dwconv.conv.weight",
                (TensorTransform("reshape", (d, 1, 1, 7)),),
                absolute=True,
            ),
            "dw_conv.bias": CheckpointBinding(f"{prefix}.dwconv.conv.bias", absolute=True),
            "norm.weight": CheckpointBinding(f"{prefix}.norm.weight", absolute=True),
            "norm.bias": CheckpointBinding(f"{prefix}.norm.bias", absolute=True),
            "pwconv1.weight": CheckpointBinding(f"{prefix}.pwconv1.weight", absolute=True),
            "pwconv1.bias": CheckpointBinding(f"{prefix}.pwconv1.bias", absolute=True),
            "pwconv2.weight": CheckpointBinding(f"{prefix}.pwconv2.weight", absolute=True),
            "pwconv2.bias": CheckpointBinding(f"{prefix}.pwconv2.bias", absolute=True),
            "gamma": CheckpointBinding(
                f"{prefix}.gamma",
                (TensorTransform("reshape", (1, 1, d)),),
                absolute=True,
            ),
        }

    def _convnext(self, x: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        dw_in = concat((history, x), dim=2)
        next_cache = self.history_slice(dw_in)
        dw = reshape(
            self.dw_conv(reshape(dw_in, (1, self.d, 1, self.out_frames + self.hist))),
            (1, self.d, self.out_frames),
        )
        dw_t = self.norm(transpose(dw, (0, 2, 1)))
        pw = self.pwconv2(gelu(self.pwconv1(dw_t), approximate=False))
        out = add(x, transpose(mul(pw, self.gamma.value()), (0, 2, 1)))
        return out, next_cache


# Causal DAC and convolution histories.
_DECODER_DIM = 1536
_RATES = (8, 8, 4, 2)
_ENCODER_RATES = tuple(reversed(_RATES))
_ENCODER_DIM = CODEC_DIM // 2 ** len(_ENCODER_RATES)


def dac_state_shapes() -> tuple[tuple[int, int, int], ...]:
    """Zero-initialize these histories once and feed each output back into the same slot."""
    shapes = [(1, CODEC_DIM, 6)]
    in_dim = _DECODER_DIM
    for idx in range(len(_RATES)):
        out_dim = _DECODER_DIM // (2 ** (idx + 1))
        shapes.extend(((1, in_dim, 1), (1, out_dim, 6), (1, out_dim, 18), (1, out_dim, 54)))
        in_dim = out_dim
    shapes.append((1, in_dim, 6))
    return tuple(shapes)


def dac_encoder_state_shapes() -> tuple[tuple[int, int, int], ...]:
    """PCM history, three residual and one stride history per block, then the post-attention convolution."""
    shapes = [(1, 1, 6)]
    channels = _ENCODER_DIM
    for stride in _ENCODER_RATES:
        shapes.extend((1, channels, length) for length in (6, 18, 54, stride))
        channels *= 2
    shapes.append((1, CODEC_DIM, 2))
    return tuple(shapes)


class _Snake1d(nn.Module):
    """The resolver derives the denominator from the same alpha as the sine argument."""

    def __init__(self, channels: int, source: str) -> None:
        shape = (1, channels, 1)
        self.alpha = nn.Parameter(shape, binding=CheckpointBinding(f"{source}.alpha", absolute=True))
        self.beta = nn.Parameter(shape, binding=CheckpointBinding(f"{source}.beta", absolute=True))
        self.op = SnakeBeta(eps=0.0)

    def forward(self, x: Tensor) -> Tensor:
        return self.op(x, self.alpha.value(), self.beta.value())


class _VocoderCausalConv1d(nn.Module):
    """Causal taps with one column per dilation phase for SSFP Conv2d."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        frames: int,
        *,
        precision: QuantizationPolicy,
        dilation: int = 1,
        kernel_size: int = 7,
    ) -> None:
        self.in_c = in_c
        self.out_c = out_c
        self.frames = frames
        self.tail = -frames % dilation
        history = (kernel_size - 1) * dilation
        length = history + frames + self.tail
        self.kernel = (kernel_size, 1) if dilation > 1 else (1, kernel_size)
        self.conv_shape = (1, in_c, length // dilation, dilation) if dilation > 1 else (1, in_c, 1, length)
        self.conv = nn.Conv2d(in_c, out_c, self.kernel, bias=True, precision=precision)
        self.history = Slice(2, frames, frames + history)
        self.crop = Slice(2, 0, frames)

    def forward(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        # Complete the last phase row without committing synthetic samples to history.
        if self.tail:
            zeros = full((1, self.in_c, self.tail), 0.0, dtype="float16")
            conv_in = concat((state, x, zeros), dim=2)
        else:
            conv_in = concat((state, x), dim=2)
        next_state = self.history(conv_in)
        out = self.conv(reshape(conv_in, self.conv_shape))
        out = reshape(out, (1, self.out_c, self.frames + self.tail))
        return (self.crop(out) if self.tail else out), next_state


class _VocoderResUnit(nn.Module):
    def __init__(
        self,
        channels: int,
        *,
        dilation: int,
        frames: int,
        source: str,
        precision: QuantizationPolicy,
    ) -> None:
        self.frames = frames
        self.channels = channels
        self.act1 = _Snake1d(channels, f"{source}.0")
        self.conv1 = _VocoderCausalConv1d(self.channels, self.channels, frames, precision=precision, dilation=dilation)
        self.act2 = _Snake1d(channels, f"{source}.2")
        self.conv2 = nn.Conv2d(self.channels, self.channels, (1, 1), bias=True, precision=precision)
        self._configure_bindings(source, channels)

    def _configure_bindings(self, source: str, channels: int) -> None:
        bindings = {}
        for attr, idx, kernel in (("conv1.conv", 1, self.conv1.kernel), ("conv2", 3, (1, 1))):
            taps = TensorTransform("reshape", (channels, channels, *kernel))
            bindings[f"{attr}.weight"] = CheckpointBinding(f"{source}.{idx}.conv.weight", (taps,), absolute=True)
            bindings[f"{attr}.bias"] = CheckpointBinding(f"{source}.{idx}.conv.bias", absolute=True)
        self.set_checkpoint_bindings(bindings)

    def forward(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        h, next_state = self.conv1(self.act1(x), state)
        h = self.conv2(reshape(self.act2(h), (1, self.channels, 1, self.frames)))
        return add(x, reshape(h, (1, self.channels, self.frames))), next_state


class DACEntry(nn.Model):
    def __init__(self, frames: int, precision: QuantizationPolicy) -> None:
        self.conv = _VocoderCausalConv1d(CODEC_DIM, _DECODER_DIM, frames, precision=precision)
        self.set_checkpoint_bindings(
            {
                "conv.conv.weight": CheckpointBinding(
                    "decoder.model.0.conv.weight",
                    (TensorTransform("reshape", (_DECODER_DIM, CODEC_DIM, 1, 7)),),
                    absolute=True,
                ),
                "conv.conv.bias": CheckpointBinding("decoder.model.0.conv.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        return self.conv(hidden, state)


class DACUpsampleBlock(nn.Model):
    """One causal transpose convolution followed by three dilated residual units."""

    def __init__(self, idx: int, in_frames: int, precision: QuantizationPolicy) -> None:
        self.rate = _RATES[idx]
        self.in_frames = in_frames
        self.in_dim = _DECODER_DIM // (2**idx)
        out_dim = self.in_dim // 2
        self.out_dim = out_dim
        source = f"decoder.model.{idx + 1}.block"
        self.act = _Snake1d(self.in_dim, f"{source}.0")
        self.up = nn.Conv2d(self.in_dim, self.out_dim * self.rate, (1, 2), bias=True, precision=precision)
        self.history = Slice(2, in_frames, in_frames + 1)
        self.residuals = nn.ModuleList(
            _VocoderResUnit(
                out_dim,
                dilation=dilation,
                frames=in_frames * self.rate,
                source=f"{source}.{i}.block",
                precision=precision,
            )
            for i, dilation in enumerate((1, 3, 9), start=2)
        )
        self._configure_bindings(source, out_dim)

    def _configure_bindings(self, source: str, out_dim: int) -> None:
        taps = polyphase_conv_transpose1d_transforms(self.in_dim, out_dim, 2 * self.rate, self.rate)
        bias = polyphase_bias_transforms(out_dim, self.rate)
        self.set_checkpoint_bindings(
            {
                "up.weight": CheckpointBinding(f"{source}.1.conv.weight", taps, absolute=True),
                "up.bias": CheckpointBinding(f"{source}.1.conv.bias", bias, absolute=True),
            }
        )

    def forward(
        self,
        x: Tensor,
        up_state: Tensor,
        res1_state: Tensor,
        res2_state: Tensor,
        res3_state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        # Kernel = 2 * stride. The previous activated sample supplies the overlapping half.
        up_in = concat((up_state, self.act(x)), dim=2)
        next_up = self.history(up_in)
        h = unpack_polyphase_conv1d(
            self.up(reshape(up_in, (1, self.in_dim, 1, self.in_frames + 1))),
            batch=1,
            out_channels=self.out_dim,
            conv_len=self.in_frames,
            stride=self.rate,
        )
        h, next_r1 = self.residuals[0](h, res1_state)
        h, next_r2 = self.residuals[1](h, res2_state)
        h, next_r3 = self.residuals[2](h, res3_state)
        return h, next_up, next_r1, next_r2, next_r3


class DACExit(nn.Model):
    def __init__(self, frames: int, precision: QuantizationPolicy) -> None:
        channels = _DECODER_DIM // 2 ** len(_RATES)
        self.act = _Snake1d(channels, "decoder.model.5")
        self.conv = _VocoderCausalConv1d(channels, 1, frames, precision=precision)
        taps = (TensorTransform("reshape", (1, channels, 1, 7)),)
        self.set_checkpoint_bindings(
            {
                "conv.conv.weight": CheckpointBinding("decoder.model.6.conv.weight", taps, absolute=True),
                "conv.conv.bias": CheckpointBinding("decoder.model.6.conv.bias", absolute=True),
            }
        )

    def forward(self, x: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        h, next_state = self.conv(self.act(x), state)
        return tanh(h), next_state


class FishDAC(nn.Module):
    """Append the waveform decoder to the codec program. Each input frame produces 512 samples."""

    def __init__(self, *, frames: int, head_bits: int, act_bits: int) -> None:
        precision = QuantizationPolicy(
            weights=WeightQuantization(bits=head_bits), activations=ActivationQuantization(bits=act_bits)
        )
        self.entry = DACEntry(frames, precision)
        blocks = []
        for idx, rate in enumerate(_RATES):
            blocks.append(DACUpsampleBlock(idx, frames, precision))
            frames *= rate
        self.blocks = nn.ModuleList(blocks)
        self.exit = DACExit(frames, precision)


class DACEncoderEntry(nn.Model):
    def __init__(self, samples: int, precision: QuantizationPolicy) -> None:
        # Keep each PCM convolution below the XH2 tensor command's input shape limit.
        block = samples // 4
        self.windows = tuple(Slice(2, i * block, (i + 1) * block) for i in range(4))
        self.conv = _VocoderCausalConv1d(1, _ENCODER_DIM, block, precision=precision)
        self.set_checkpoint_bindings(
            {
                "conv.conv.weight": CheckpointBinding(
                    "encoder.block.0.conv.weight",
                    (TensorTransform("reshape", (_ENCODER_DIM, 1, 1, 7)),),
                    absolute=True,
                ),
                "conv.conv.bias": CheckpointBinding("encoder.block.0.conv.bias", absolute=True),
            }
        )

    def forward(self, pcm: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        outputs = []
        for window in self.windows:
            out, state = self.conv(window(pcm), state)
            outputs.append(out)
        return concat(tuple(outputs), dim=2), state


class DACDownsampleBlock(nn.Model):
    """Three causal residual units followed by a kernel-2S convolution at stride S."""

    def __init__(self, idx: int, in_frames: int, precision: QuantizationPolicy) -> None:
        self.rate = _ENCODER_RATES[idx]
        self.in_frames = in_frames
        self.in_dim = _ENCODER_DIM * 2**idx
        self.out_dim = self.in_dim * 2
        self.last = idx == len(_ENCODER_RATES) - 1
        source = f"encoder.block.{idx + 1}.block"
        self.residuals = nn.ModuleList(
            _VocoderResUnit(
                self.in_dim,
                dilation=dilation,
                frames=in_frames,
                source=f"{source}.{i}.block",
                precision=precision,
            )
            for i, dilation in enumerate((1, 3, 9))
        )
        self.act = _Snake1d(self.in_dim, f"{source}.3")
        kernel = (1, 2 * self.rate)
        self.down = nn.Conv2d(self.in_dim, self.out_dim, kernel, stride=(1, self.rate), bias=True, precision=precision)
        self.history = Slice(2, in_frames, in_frames + self.rate)
        self.set_checkpoint_bindings(
            {
                "down.weight": CheckpointBinding(
                    f"{source}.4.conv.weight",
                    (TensorTransform("reshape", (self.out_dim, self.in_dim, *kernel)),),
                    absolute=True,
                ),
                "down.bias": CheckpointBinding(f"{source}.4.conv.bias", absolute=True),
            }
        )

    def forward(
        self,
        x: Tensor,
        res1_state: Tensor,
        res2_state: Tensor,
        res3_state: Tensor,
        down_state: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        h, next_r1 = self.residuals[0](x, res1_state)
        h, next_r2 = self.residuals[1](h, res2_state)
        h, next_r3 = self.residuals[2](h, res3_state)
        # The preceding S activated samples supply the first half of the first kernel.
        down_in = concat((down_state, self.act(h)), dim=2)
        next_down = self.history(down_in)
        h = self.down(reshape(down_in, (1, self.in_dim, 1, self.in_frames + self.rate)))
        h = reshape(h, (1, self.out_dim, self.in_frames // self.rate))
        if self.last:
            h = transpose(h, (0, 2, 1))
        return h, next_r1, next_r2, next_r3, next_down


class DACEncoderExit(nn.Model):
    """Finish the fourth block after its Transformer and return channels-first latents."""

    def __init__(self, frames: int, precision: QuantizationPolicy) -> None:
        self.norm = nn.RMSNorm(CODEC_DIM, eps=1e-5)
        self.act = _Snake1d(CODEC_DIM, "encoder.block.5")
        self.conv = _VocoderCausalConv1d(CODEC_DIM, CODEC_DIM, frames, kernel_size=3, precision=precision)
        self.set_checkpoint_bindings(
            {
                "norm.weight": CheckpointBinding("encoder.block.4.block.5.norm.weight", absolute=True),
                "conv.conv.weight": CheckpointBinding(
                    "encoder.block.6.conv.weight",
                    (TensorTransform("reshape", (CODEC_DIM, CODEC_DIM, 1, 3)),),
                    absolute=True,
                ),
                "conv.conv.bias": CheckpointBinding("encoder.block.6.conv.bias", absolute=True),
            }
        )

    def forward(self, hidden: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        return self.conv(self.act(transpose(self.norm(hidden), (0, 2, 1))), state)


class FishDACEncoder(nn.Module):
    """Reduce mono PCM to one Transformer input per 512 samples. Call exit after the four attention layers."""

    def __init__(self, *, frames: int, head_bits: int, act_bits: int) -> None:
        precision = QuantizationPolicy(
            weights=WeightQuantization(bits=head_bits), activations=ActivationQuantization(bits=act_bits)
        )
        length = frames * prod(_ENCODER_RATES)
        self.entry = DACEncoderEntry(length, precision)
        blocks = []
        for idx, rate in enumerate(_ENCODER_RATES):
            blocks.append(DACDownsampleBlock(idx, length, precision))
            length //= rate
        self.blocks = nn.ModuleList(blocks)
        self.exit = DACEncoderExit(frames, precision)


# Residual vector quantization and codebook lookup.
CODEBOOK_DIM = 8
SEARCH_WIDTH = 64
_CODEBOOK_SIZES = (SEMANTIC_CODEBOOK_SIZE,) + (RESIDUAL_CODEBOOK_SIZE,) * (NUM_CODEBOOKS - 1)


class StreamingRVQEncoder(nn.Model):
    """Select one semantic and nine residual indices per frame, in parallel across frames."""

    def __init__(self, *, chunk_size: int) -> None:
        if chunk_size != CODEC_ENCODER_CHUNK_SIZE:
            raise ValueError(f"Drama 3 RVQ expects {CODEC_ENCODER_CHUNK_SIZE} frames per chunk")
        self.chunk_size = chunk_size
        self.final_norm = nn.RMSNorm(CODEC_DIM, eps=1e-5)
        # Keep the eight-dimensional distance search in FP16. The 56 extra lanes are zero in both operands.
        self.projections = nn.ModuleList(nn.Linear(CODEC_DIM, SEARCH_WIDTH, precision=None) for _ in _CODEBOOK_SIZES)
        self.normalized_codebooks = nn.ModuleList(
            nn.Linear(SEARCH_WIDTH, size, bias=False, precision=None) for size in _CODEBOOK_SIZES
        )
        # The decoder's tables already include out_proj and its bias. The last code needs no reconstruction.
        self.projected_codebooks = nn.ModuleList(nn.Embedding(size, CODEC_DIM) for size in _CODEBOOK_SIZES[:-1])
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        pad_rows = (TensorTransform.pad(axis=0, after=SEARCH_WIDTH - CODEBOOK_DIM),)
        pad_cols = (TensorTransform.pad(axis=1, after=SEARCH_WIDTH - CODEBOOK_DIM),)
        bindings = {"final_norm.weight": CheckpointBinding("pre_module.norm.weight")}
        for i in range(NUM_CODEBOOKS):
            prefix = "semantic_quantizer.quantizers.0" if i == 0 else f"quantizer.quantizers.{i - 1}"
            bindings[f"projections.{i}.weight"] = CheckpointBinding(f"{prefix}.in_proj.weight", pad_rows)
            bindings[f"projections.{i}.bias"] = CheckpointBinding(f"{prefix}.in_proj.bias", pad_rows)
            book = f"normalized_codebooks.{i}.weight"
            bindings[book] = CheckpointBinding(book, pad_cols)
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor) -> Tensor:
        residual = self.final_norm(hidden)
        codes = []
        for i, (project, search) in enumerate(zip(self.projections, self.normalized_codebooks, strict=True)):
            # With unit-norm rows, dividing all scores by the same query norm leaves argmax unchanged.
            ids = argmax(search(project(residual)), dim=-1)
            codes.append(reshape(ids, (1, 1, self.chunk_size)))
            if i < NUM_CODEBOOKS - 1:
                residual = sub(residual, self.projected_codebooks[i](ids))
        return concat(tuple(codes), dim=1)


class StreamingRVQEntry(nn.Model):
    """Decode local code indices using tables with each output projection and bias folded in."""

    def __init__(self, *, chunk_size: int) -> None:
        self.chunk_size = chunk_size
        self.projected_codebooks = nn.ModuleList(nn.Embedding(size, CODEC_DIM) for size in _CODEBOOK_SIZES)
        self.select = tuple(Slice(1, i, i + 1) for i in range(NUM_CODEBOOKS))

    def forward(self, codes: Tensor) -> Tensor:
        # The default MTP sampler can return residual IDs above 1023. Clamp only for the codec.
        values = [
            table(minimum(reshape(select(codes), (1, self.chunk_size)), size - 1))
            for table, select, size in zip(self.projected_codebooks, self.select, _CODEBOOK_SIZES, strict=True)
        ]
        residual = values[1]
        for value in values[2:]:
            residual = add(residual, value)
        return add(values[0], residual)


# Reference audio to codes.
class StreamingDownsampleStage(StreamingConvNeXt):
    """The stride equals the kernel size, so only the depthwise ConvNeXt filter needs history."""

    def __init__(self, *, stage_idx: int, in_frames: int, head_bits: int, act_bits: int) -> None:
        precision = QuantizationPolicy(
            weights=WeightQuantization(bits=head_bits), activations=ActivationQuantization(bits=act_bits)
        )
        super().__init__(in_frames // 2, precision)
        self.in_frames = in_frames
        self.last = stage_idx == 1
        self.down = nn.Conv2d(self.d, self.d, (1, 2), stride=(1, 2), bias=True, precision=precision)
        self._configure_bindings(stage_idx)

    def _configure_bindings(self, stage_idx: int) -> None:
        prefix = f"quantizer.downsample.{stage_idx}"
        self.set_checkpoint_bindings(
            {
                "down.weight": CheckpointBinding(
                    f"{prefix}.0.conv.weight",
                    (TensorTransform("reshape", (self.d, self.d, 1, 2)),),
                    absolute=True,
                ),
                "down.bias": CheckpointBinding(f"{prefix}.0.conv.bias", absolute=True),
                **self._convnext_bindings(f"{prefix}.1"),
            }
        )

    def forward(self, hidden: Tensor, history: Tensor) -> tuple[Tensor, Tensor]:
        x = self.down(reshape(hidden, (1, self.d, 1, self.in_frames)))
        out, next_cache = self._convnext(reshape(x, (1, self.d, self.out_frames)), history)
        return (transpose(out, (0, 2, 1)) if self.last else out), next_cache


class CodecEncoder(nn.Module):
    """One fixed PCM block to ten local codebooks. No decoder post-module or upsampling."""

    def __init__(self, *, chunk_size: int, attention_bits: int, ffn_bits: int, head_bits: int, act_bits: int) -> None:
        if chunk_size != CODEC_ENCODER_CHUNK_SIZE:
            raise ValueError(f"Drama 3 codec encoder expects {CODEC_ENCODER_CHUNK_SIZE} frames per chunk")

        def layers(depth: int, window: int, rate: int) -> nn.ModuleList:
            length = CODEC_ENCODER_MAX_POSITIONS * rate
            cos = DerivedConstant(
                f"fish_drama3.codec_encoder.cos.c{length}",
                (length, CODEC_HEAD_DIM),
                "float16",
                CodecRopeTable(length, CODEC_HEAD_DIM, 10000.0, False),
            )
            sin = DerivedConstant(
                f"fish_drama3.codec_encoder.sin.c{length}",
                (length, CODEC_HEAD_DIM),
                "float16",
                CodecRopeTable(length, CODEC_HEAD_DIM, 10000.0, True),
            )
            return nn.ModuleList(
                (
                    StreamingPreTransformerLayer(
                        chunk_size=chunk_size * rate,
                        attention_bits=attention_bits,
                        ffn_bits=ffn_bits,
                        act_bits=act_bits,
                        cos_table=cos,
                        sin_table=sin,
                        window=window,
                    )
                    for _ in range(depth)
                ),
            )

        dac_frames = chunk_size * DAC_FRAMES_PER_CODE
        self.dac = FishDACEncoder(frames=dac_frames, head_bits=head_bits, act_bits=act_bits)
        self.dac_layers = layers(DAC_ENCODER_LAYERS, DAC_ENCODER_WINDOW, DAC_FRAMES_PER_CODE)
        self.downsample_0 = StreamingDownsampleStage(
            stage_idx=0, in_frames=dac_frames, head_bits=head_bits, act_bits=act_bits
        )
        self.downsample_1 = StreamingDownsampleStage(
            stage_idx=1, in_frames=dac_frames // 2, head_bits=head_bits, act_bits=act_bits
        )
        self.layers = layers(CODEC_LAYERS, CODEC_WINDOW, 1)
        self.rvq = StreamingRVQEncoder(chunk_size=chunk_size)


# Generated codes to audio.
class StreamingUpsampleStage(StreamingConvNeXt):
    """Stride-two TransConv1d and ConvNeXt with six frames of depthwise convolution history."""

    def __init__(self, *, stage_idx: int, in_frames: int, head_bits: int, act_bits: int) -> None:
        d = CODEC_DIM
        self.in_frames = in_frames
        self.factor = 2
        self.apply_norm = stage_idx == 0
        if self.apply_norm:
            self.final_norm = nn.RMSNorm(d, eps=1e-5)
        precision = QuantizationPolicy(
            weights=WeightQuantization(bits=head_bits), activations=ActivationQuantization(bits=act_bits)
        )
        self.trans_conv = nn.Conv2d(d, d * self.factor, (1, 1), bias=True, precision=precision)
        super().__init__(in_frames * self.factor, precision)
        self._configure_bindings(stage_idx)

    def _configure_bindings(self, stage_idx: int) -> None:
        d, factor = self.d, self.factor
        bindings: dict[str, CheckpointBinding] = {}
        if self.apply_norm:
            bindings["final_norm.weight"] = CheckpointBinding("quantizer.post_module.norm.weight", absolute=True)
        up_prefix = f"quantizer.upsample.{stage_idx}"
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
                **self._convnext_bindings(f"{up_prefix}.1"),
            }
        )
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, upsample_cache: Tensor) -> tuple[Tensor, Tensor]:
        x = hidden
        if self.apply_norm:
            x = transpose(self.final_norm(x), (0, 2, 1))
        x = unpack_polyphase_conv1d(
            self.trans_conv(reshape(x, (1, self.d, 1, self.in_frames))),
            batch=1,
            out_channels=self.d,
            conv_len=self.in_frames,
            stride=self.factor,
        )
        return self._convnext(x, upsample_cache)


class CodecDecoder(nn.Module):
    """One streaming RVQ-to-PCM invocation, with persistent KV and explicit convolution histories."""

    def __init__(
        self,
        *,
        chunk_size: int,
        attention_bits: int,
        ffn_bits: int,
        head_bits: int,
        act_bits: int,
    ) -> None:
        if chunk_size != CODEC_CHUNK_SIZE:
            raise ValueError(f"Drama 3 codec expects {CODEC_CHUNK_SIZE} frames per chunk")
        rope_len = CODEC_MAX_POSITIONS + chunk_size - 1
        cos_table = DerivedConstant(
            f"fish_drama3.codec_decoder.cos.c{rope_len}",
            (rope_len, CODEC_HEAD_DIM),
            "float16",
            CodecRopeTable(rope_len, CODEC_HEAD_DIM, 10000.0, False),
        )
        sin_table = DerivedConstant(
            f"fish_drama3.codec_decoder.sin.c{rope_len}",
            (rope_len, CODEC_HEAD_DIM),
            "float16",
            CodecRopeTable(rope_len, CODEC_HEAD_DIM, 10000.0, True),
        )
        self.entry = StreamingRVQEntry(chunk_size=chunk_size)
        self.layers = nn.ModuleList(
            (
                StreamingPreTransformerLayer(
                    chunk_size=chunk_size,
                    attention_bits=attention_bits,
                    ffn_bits=ffn_bits,
                    act_bits=act_bits,
                    cos_table=cos_table,
                    sin_table=sin_table,
                )
                for _ in range(CODEC_LAYERS)
            ),
        )
        self.upsample_0 = StreamingUpsampleStage(
            stage_idx=0, in_frames=chunk_size, head_bits=head_bits, act_bits=act_bits
        )
        self.upsample_1 = StreamingUpsampleStage(
            stage_idx=1, in_frames=2 * chunk_size, head_bits=head_bits, act_bits=act_bits
        )
        # Preserve low-level waveform detail in the DAC convolutions.
        self.dac = FishDAC(frames=DAC_FRAMES_PER_CODE * chunk_size, head_bits=head_bits, act_bits=16)
