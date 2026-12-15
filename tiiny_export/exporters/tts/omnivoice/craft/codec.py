"""Craft DAC codec head and tail graphs for OmniVoice TTS."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    Slice,
    SnakeBeta,
    Tensor,
    TensorTransform,
    add,
    concat,
    mul,
    nn,
    pad,
    reshape,
    squeeze,
    transpose,
    unsqueeze,
)
from tiiny_craft.weights.policy import ActivationQuantization, QuantizationPolicy, WeightQuantization
from tiiny_export.exporters.common.craft.graph import (
    ComponentGraph,
    GraphBuilder,
    polyphase_bias_transforms,
    polyphase_conv_transpose1d_transforms,
    unpack_polyphase_conv1d,
)


# A16 keeps the small waveform features intact across the DAC upsampling stages.
_CODEC_INT8 = QuantizationPolicy(weights=WeightQuantization(bits=8), activations=ActivationQuantization(bits=16))


@dataclass(frozen=True)
class OmniVoiceCodecConfig:
    """Architecture parameters for OmniVoice's split Higgs/DAC acoustic decoder."""

    num_quantizers: int
    codebook_dim: int
    codec_hidden_size: int
    acoustic_hidden_size: int
    decoder_hidden_size: int
    upsampling_ratios: tuple[int, ...]
    head_blocks: int = 2

    def __post_init__(self) -> None:
        positive = (
            self.num_quantizers,
            self.codebook_dim,
            self.codec_hidden_size,
            self.acoustic_hidden_size,
            self.decoder_hidden_size,
            self.head_blocks,
        )
        if min(positive) <= 0 or not self.upsampling_ratios or any(r <= 0 for r in self.upsampling_ratios):
            raise ValueError("OmniVoice codec dimensions and upsampling ratios must be positive")
        if self.head_blocks >= len(self.upsampling_ratios):
            raise ValueError("head_blocks must leave at least one DAC block for codec_tail")
        divisor = 2 ** len(self.upsampling_ratios)
        if self.decoder_hidden_size % divisor:
            raise ValueError(f"decoder_hidden_size {self.decoder_hidden_size} must be divisible by {divisor}")

    @property
    def head_ratios(self) -> tuple[int, ...]:
        return self.upsampling_ratios[: self.head_blocks]

    @property
    def tail_ratios(self) -> tuple[int, ...]:
        return self.upsampling_ratios[self.head_blocks :]

    @property
    def head_scale(self) -> int:
        return math.prod(self.head_ratios)

    @property
    def tail_scale(self) -> int:
        return math.prod(self.tail_ratios)

    @property
    def head_out_channels(self) -> int:
        return self.decoder_hidden_size // (2**self.head_blocks)

    @property
    def tail_out_channels(self) -> int:
        return self.decoder_hidden_size // (2 ** len(self.upsampling_ratios))

    @classmethod
    def from_dicts(cls, model_cfg: dict[str, Any], codec_cfg: dict[str, Any]) -> OmniVoiceCodecConfig:
        acoustic = codec_cfg["acoustic_model_config"]
        semantic = codec_cfg["semantic_model_config"]
        acoustic_hidden_size = int(acoustic.get("hidden_size", 256))
        semantic_hidden_size = int(semantic.get("hidden_size", 768))
        return cls(
            num_quantizers=int(model_cfg["num_audio_codebook"]),
            codebook_dim=int(codec_cfg.get("codebook_dim", 64)),
            codec_hidden_size=acoustic_hidden_size + semantic_hidden_size,
            acoustic_hidden_size=acoustic_hidden_size,
            decoder_hidden_size=int(acoustic.get("decoder_hidden_size", 1024)),
            upsampling_ratios=tuple(int(v) for v in acoustic["upsampling_ratios"]),
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> OmniVoiceCodecConfig:
        root = Path(model_dir)
        model_cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        codec_cfg = json.loads((root / "audio_tokenizer" / "config.json").read_text(encoding="utf-8"))
        return cls.from_dicts(model_cfg, codec_cfg)


def _zero_interleave_1d(x: Tensor, *, batch: int, channels: int, length: int, stride: int) -> Tensor:
    """Return NCHW tensor with a singleton H axis and zeros inserted between samples."""
    if stride == 1:
        return reshape(x, (batch, channels, 1, length))
    x5 = reshape(x, (batch, channels, 1, length, 1))
    zeros = mul(x5, 0.0)
    interleaved = reshape(
        concat((x5, *(zeros for _ in range(stride - 1))), dim=4),
        (batch, channels, 1, length * stride),
    )
    return Slice(3, 0, (length - 1) * stride + 1)(interleaved)


class _Conv1dAs2d(nn.Module):
    """Keep the INT8 DAC time-major, using the second spatial axis for dilation phases."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        padding: int = 0,
        dilation: int = 1,
        bias: bool = True,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        if 2 * padding != dilation * (kernel_size - 1):
            raise ValueError("DAC residual convolutions must preserve the time axis")
        self.padding = padding
        self.dilation = dilation
        self.channels_last = precision is not None
        phases = self.channels_last and dilation > 1
        kernel = (kernel_size, 1) if phases else (1, kernel_size)
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel,
            padding=(0, 0 if phases else padding),
            dilation=(1, 1 if phases else dilation),
            layout="NHWC" if self.channels_last else "NCHW",
            bias=bias,
            precision=precision,
        )
        bindings: dict[str, CheckpointBinding] = {
            "conv.weight": CheckpointBinding(
                "weight",
                (TensorTransform("reshape", (out_channels, in_channels, *kernel)),),
            ),
        }
        if bias:
            bindings["conv.bias"] = CheckpointBinding("bias")
        self.set_checkpoint_bindings(bindings)

    def forward(self, x: Tensor, *, length: int) -> Tensor:
        if not self.channels_last:
            out = self.conv(reshape(x, (1, self.in_channels, 1, length)))
            return reshape(out, (1, self.out_channels, length))
        if self.dilation == 1:
            out = self.conv(reshape(x, (1, 1, length, self.in_channels)))
            return reshape(out, (1, length, self.out_channels))
        # Each column contains one residue class of time. Complete the last row in the existing halo.
        tail = -length % self.dilation
        padded = pad(x, (0, 0, self.padding, self.padding + tail))
        rows = (length + 2 * self.padding + tail) // self.dilation
        out = self.conv(reshape(padded, (1, rows, self.dilation, self.in_channels)))
        out = reshape(out, (1, length + tail, self.out_channels))
        return Slice(1, 0, length)(out) if tail else out


class _DacUpsample(nn.Module):
    """Emit all stride phases of a DAC transposed convolution in final sample order."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.conv = nn.Conv2d(
            in_channels, out_channels * stride, (1, 3), padding=(0, 1), bias=True, layout="NHWC", precision=_CODEC_INT8
        )
        # Sample n*s+p uses input n+j at tap ceil(s/2)+p-s*j. One zero tap covers both edges.
        width = 2 * stride
        taps = tuple(
            tap if 0 <= tap < width else width
            for phase in range(stride)
            for offset in (-1, 0, 1)
            for tap in (math.ceil(stride / 2) + phase - stride * offset,)
        )
        weights = (
            TensorTransform("reshape", (in_channels, out_channels, width)),
            TensorTransform.pad(axis=2, after=1),
            TensorTransform.take(axis=2, indices=taps),
            TensorTransform("reshape", (in_channels, out_channels, stride, 3)),
            TensorTransform.transpose(2, 1, 0, 3),
            TensorTransform("reshape", (stride * out_channels, in_channels, 1, 3)),
        )
        bias = TensorTransform.take(axis=0, indices=tuple(range(out_channels)) * stride)
        self.set_checkpoint_bindings(
            {"conv.weight": CheckpointBinding("weight", weights), "conv.bias": CheckpointBinding("bias", (bias,))}
        )

    def forward(self, x: Tensor, *, length: int) -> Tensor:
        packed = self.conv(reshape(x, (1, 1, length, self.in_channels)))
        return reshape(packed, (1, length * self.stride, self.out_channels))


class _ConvTranspose1dAs2d(nn.Module):
    """ConvTranspose1d lowered via polyphase Conv2d or zero interleaving."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        stride: int,
        padding: int,
        output_padding: int = 0,
        bias: bool = True,
        use_polyphase: bool = True,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.use_polyphase = bool(use_polyphase and kernel_size % stride == 0)

        if self.use_polyphase:
            sub_kernel = kernel_size // stride
            self.sub_kernel = sub_kernel
            self.conv = nn.Conv2d(
                in_channels,
                out_channels * stride,
                (1, sub_kernel),
                stride=(1, 1),
                padding=(0, sub_kernel - 1),
                bias=bias,
                precision=precision,
            )
            bindings: dict[str, CheckpointBinding] = {
                "conv.weight": CheckpointBinding(
                    "weight",
                    polyphase_conv_transpose1d_transforms(in_channels, out_channels, kernel_size, stride),
                ),
            }
            if bias:
                bindings["conv.bias"] = CheckpointBinding("bias", polyphase_bias_transforms(out_channels, stride))
            self.set_checkpoint_bindings(bindings)
            return

        self.pad_left = kernel_size - 1 - padding
        self.pad_right = kernel_size - 1 - padding + output_padding
        if self.pad_left < 0 or self.pad_right < 0:
            raise ValueError("ConvTranspose1d effective padding must be nonnegative")
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            (1, kernel_size),
            stride=(1, 1),
            padding=(0, 0),
            bias=bias,
            precision=precision,
        )
        bindings = {
            "conv.weight": CheckpointBinding(
                "weight",
                (
                    TensorTransform.transpose(1, 0, 2),
                    TensorTransform.take(axis=2, indices=tuple(range(kernel_size - 1, -1, -1))),
                    TensorTransform("reshape", (out_channels, in_channels, 1, kernel_size)),
                ),
            ),
        }
        if bias:
            bindings["conv.bias"] = CheckpointBinding("bias")
        self.set_checkpoint_bindings(bindings)

    def forward(self, x: Tensor, *, length: int) -> Tensor:
        out_len = (length - 1) * self.stride - 2 * self.padding + self.kernel_size + self.output_padding
        if self.use_polyphase:
            conv_len = length + self.sub_kernel - 1
            packed = self.conv(reshape(x, (1, self.in_channels, 1, length)))
            raw = unpack_polyphase_conv1d(
                packed,
                batch=1,
                out_channels=self.out_channels,
                conv_len=conv_len,
                stride=self.stride,
            )
            if self.padding == 0 and out_len == conv_len * self.stride:
                return raw
            return Slice(2, self.padding, self.padding + out_len)(raw)

        spaced = _zero_interleave_1d(x, batch=1, channels=self.in_channels, length=length, stride=self.stride)
        if self.pad_left > 0 or self.pad_right > 0:
            spaced = pad(spaced, (self.pad_left, self.pad_right))
        out = self.conv(spaced)
        return reshape(out, (1, self.out_channels, out_len))


class _Snake1d(nn.Module):
    """DAC Snake1d activation backed by resolver-computed safe inverse-alpha denominator."""

    def __init__(self, channels: int, *, channels_last: bool) -> None:
        shape = (1, 1, channels) if channels_last else (1, channels, 1)
        transforms = (TensorTransform("reshape", shape),) if channels_last else ()
        self.alpha = nn.Parameter(shape, binding=CheckpointBinding("alpha", transforms))
        self.beta = nn.Parameter(shape, binding=CheckpointBinding("snake_beta_safe", transforms))
        self.op = SnakeBeta(eps=0.0)

    def forward(self, x: Tensor) -> Tensor:
        return self.op(x, self.alpha.value(), self.beta.value())


class _DacResidualUnit(nn.Module):
    """DAC dilated 1D residual unit."""

    def __init__(self, channels: int, *, dilation: int, precision: QuantizationPolicy | None) -> None:
        self.snake1 = _Snake1d(channels, channels_last=precision is not None)
        self.conv1 = _Conv1dAs2d(
            channels, channels, 7, padding=3 * dilation, dilation=dilation, bias=True, precision=precision
        )
        self.snake2 = _Snake1d(channels, channels_last=precision is not None)
        self.conv2 = _Conv1dAs2d(channels, channels, 1, padding=0, bias=True, precision=precision)

    def forward(self, x: Tensor, *, length: int) -> Tensor:
        out = self.conv1(self.snake1(x), length=length)
        out = self.conv2(self.snake2(out), length=length)
        return add(x, out)


class OmniVoiceDacDecoderBlock(nn.Model):
    """One DAC decoder upsampling block matching HiggsAudioV2Tokenizer `_adjust_dac_decoder`."""

    def __init__(
        self,
        cfg: OmniVoiceCodecConfig,
        *,
        block_index: int,
        input_length: int,
        use_polyphase: bool = True,
        precision: QuantizationPolicy | None = None,
    ) -> None:
        stride = cfg.upsampling_ratios[block_index]
        in_channels = cfg.decoder_hidden_size // (2**block_index)
        out_channels = cfg.decoder_hidden_size // (2 ** (block_index + 1))
        self.input_length = input_length
        self.output_length = input_length * stride
        channels_last = precision is not None
        self.head_end = channels_last and block_index == cfg.head_blocks - 1
        self.tail_start = channels_last and block_index == cfg.head_blocks
        self.snake1 = _Snake1d(in_channels, channels_last=channels_last)
        if channels_last:
            self.conv_t1 = _DacUpsample(in_channels, out_channels, stride)
        else:
            self.conv_t1 = _ConvTranspose1dAs2d(
                in_channels,
                out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
                output_padding=stride % 2,
                bias=True,
                use_polyphase=use_polyphase,
            )
        self.res_unit1 = _DacResidualUnit(out_channels, dilation=1, precision=precision)
        self.res_unit2 = _DacResidualUnit(out_channels, dilation=3, precision=precision)
        self.res_unit3 = _DacResidualUnit(out_channels, dilation=9, precision=precision)

    def forward(self, x: Tensor) -> Tensor:
        if self.tail_start:
            x = transpose(x, (0, 2, 1))
        hidden = self.conv_t1(self.snake1(x), length=self.input_length)
        out_len = self.output_length
        hidden = self.res_unit1(hidden, length=out_len)
        hidden = self.res_unit2(hidden, length=out_len)
        hidden = self.res_unit3(hidden, length=out_len)
        return transpose(hidden, (0, 2, 1)) if self.head_end else hidden


class OmniVoicePackedCodecEntry(nn.Model):
    """Project all codebooks at once with the precomputed RVQ and fc2 weights."""

    def __init__(self, cfg: OmniVoiceCodecConfig, *, frames: int) -> None:
        self.frames = frames
        self.width = cfg.num_quantizers * cfg.codebook_dim
        self.pack_tail = self.width % 64 != 0
        transforms = ()
        if self.pack_tail:
            self.fc2 = nn.Conv2d(
                self.width, cfg.acoustic_hidden_size, (1, 1), layout="NHWC", bias=True, precision=_CODEC_INT8
            )
            transforms = (TensorTransform("reshape", (cfg.acoustic_hidden_size, self.width, 1, 1)),)
        else:
            self.fc2 = nn.Linear(self.width, cfg.acoustic_hidden_size, bias=True, precision=_CODEC_INT8)
        self.conv1 = _Conv1dAs2d(
            cfg.acoustic_hidden_size, cfg.decoder_hidden_size, 7, padding=3, bias=True, precision=_CODEC_INT8
        )
        self.set_checkpoint_bindings(
            {
                "fc2.weight": CheckpointBinding("craft.omnivoice.rvq_fc2.weight", transforms, absolute=True),
                "fc2.bias": CheckpointBinding("craft.omnivoice.rvq_fc2.bias", absolute=True),
                "conv1.conv.weight": CheckpointBinding(
                    "acoustic_decoder.conv1.weight",
                    (TensorTransform("reshape", (cfg.decoder_hidden_size, cfg.acoustic_hidden_size, 1, 7)),),
                    absolute=True,
                ),
                "conv1.conv.bias": CheckpointBinding("acoustic_decoder.conv1.bias", absolute=True),
            }
        )

    def forward(self, codebook_embeds: Tensor) -> Tensor:
        x = reshape(transpose(codebook_embeds, (1, 2, 0, 3)), (1, self.frames, self.width))
        if self.pack_tail:
            x = squeeze(self.fc2(unsqueeze(x, dim=1)), dim=1)
        else:
            x = self.fc2(x)
        return self.conv1(x, length=self.frames)


class OmniVoiceCodecHeadEntry(nn.Model):
    """RVQ output projections summed, projected via fc2, and transformed by acoustic_decoder.conv1."""

    def __init__(self, cfg: OmniVoiceCodecConfig, *, frames: int) -> None:
        self.frames = frames
        self.num_quantizers = cfg.num_quantizers
        self.codebook_dim = cfg.codebook_dim
        bindings: dict[str, CheckpointBinding] = {
            "fc2.weight": CheckpointBinding("fc2.weight", absolute=True),
            "fc2.bias": CheckpointBinding("fc2.bias", absolute=True),
            "conv1.conv.weight": CheckpointBinding(
                "acoustic_decoder.conv1.weight",
                (TensorTransform("reshape", (cfg.decoder_hidden_size, cfg.acoustic_hidden_size, 1, 7)),),
                absolute=True,
            ),
            "conv1.conv.bias": CheckpointBinding("acoustic_decoder.conv1.bias", absolute=True),
        }
        for i in range(cfg.num_quantizers):
            attr = f"proj_{i}"
            setattr(self, attr, nn.Linear(cfg.codebook_dim, cfg.codec_hidden_size, bias=True, precision=None))
            bindings[f"{attr}.weight"] = CheckpointBinding(
                f"quantizer.quantizers.{i}.project_out.weight", absolute=True
            )
            bindings[f"{attr}.bias"] = CheckpointBinding(f"quantizer.quantizers.{i}.project_out.bias", absolute=True)
        self.fc2 = nn.Linear(cfg.codec_hidden_size, cfg.acoustic_hidden_size, bias=True, precision=None)
        self.conv1 = _Conv1dAs2d(
            cfg.acoustic_hidden_size,
            cfg.decoder_hidden_size,
            7,
            padding=3,
            bias=True,
        )
        self.set_checkpoint_bindings(bindings)

    def forward(self, codebook_embeds: Tensor) -> Tensor:
        accum = getattr(self, "proj_0")(reshape(Slice(0, 0, 1)(codebook_embeds), (1, self.frames, self.codebook_dim)))
        for i in range(1, self.num_quantizers):
            sliced = reshape(Slice(0, i, i + 1)(codebook_embeds), (1, self.frames, self.codebook_dim))
            accum = add(accum, getattr(self, f"proj_{i}")(sliced))
        acoustic = transpose(self.fc2(accum), (0, 2, 1))
        return self.conv1(acoustic, length=self.frames)


class OmniVoiceCodecTailExit(nn.Model):
    """Final DAC Snake1d + conv2 waveform projection (identity final activation)."""

    def __init__(self, cfg: OmniVoiceCodecConfig, *, length: int, precision: QuantizationPolicy | None = None) -> None:
        self.length = length
        self.channels_last = precision is not None
        self.snake1 = _Snake1d(cfg.tail_out_channels, channels_last=self.channels_last)
        self.conv2 = _Conv1dAs2d(cfg.tail_out_channels, 1, kernel_size=7, padding=3, bias=True, precision=precision)

    def forward(self, hidden: Tensor) -> Tensor:
        samples = self.conv2(self.snake1(hidden), length=self.length)
        return reshape(samples, (1, 1, self.length)) if self.channels_last else samples


def build_omnivoice_codec_head(
    cfg: OmniVoiceCodecConfig,
    *,
    frames: int = 32,
    use_polyphase: bool = True,
    bits: int = 8,
    act_bits: int = 8,
) -> ComponentGraph:
    """Build Craft graph for OmniVoice codec_head (RVQ projections -> first two DAC blocks)."""
    if type(frames) is not int or frames <= 0:
        raise ValueError("frames must be a positive integer")
    inputs = {"codebook_embeds": tir.TensorSpec((cfg.num_quantizers, 1, frames, cfg.codebook_dim))}
    outputs = {"hidden_states": tir.TensorSpec((1, cfg.head_out_channels, frames * cfg.head_scale))}
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)

    precision = (
        QuantizationPolicy(weights=WeightQuantization(bits=bits), activations=ActivationQuantization(bits=act_bits))
        if act_bits == 16
        else None
    )
    entry = OmniVoicePackedCodecEntry if precision is not None else OmniVoiceCodecHeadEntry
    entry_stage = builder.stage(entry(cfg, frames=frames), prefix="")
    hidden = graph.call(entry_stage, graph.input("codebook_embeds"))
    cur_len = frames
    for idx in range(cfg.head_blocks):
        block = OmniVoiceDacDecoderBlock(
            cfg,
            block_index=idx,
            input_length=cur_len,
            use_polyphase=use_polyphase,
            precision=precision,
        )
        stage = builder.stage(block, prefix=f"acoustic_decoder.block.{idx}")
        hidden = graph.call(stage, hidden)
        cur_len *= cfg.upsampling_ratios[idx]

    program = graph.build({"hidden_states": hidden})
    return builder.finish(f"codec_head_{frames}", "codec_head", program, inputs, outputs)


def build_omnivoice_codec_tail(
    cfg: OmniVoiceCodecConfig,
    *,
    length: int = 1280,
    use_polyphase: bool = False,
    bits: int = 8,
    act_bits: int = 8,
) -> ComponentGraph:
    """Build Craft graph for OmniVoice codec_tail (remaining DAC blocks -> waveform)."""
    if type(length) is not int or length <= 0 or length % cfg.head_scale:
        raise ValueError(f"Codec tail length must be a positive multiple of {cfg.head_scale}")
    inputs = {"hidden_states": tir.TensorSpec((1, cfg.head_out_channels, length))}
    outputs = {"waveform": tir.TensorSpec((1, 1, length * cfg.tail_scale))}
    builder = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs)

    hidden = graph.input("hidden_states")
    precision = (
        QuantizationPolicy(weights=WeightQuantization(bits=bits), activations=ActivationQuantization(bits=act_bits))
        if act_bits == 16
        else None
    )
    cur_len = length
    for idx in range(cfg.head_blocks, len(cfg.upsampling_ratios)):
        block = OmniVoiceDacDecoderBlock(
            cfg, block_index=idx, input_length=cur_len, use_polyphase=use_polyphase, precision=precision
        )
        stage = builder.stage(block, prefix=f"acoustic_decoder.block.{idx}")
        hidden = graph.call(stage, hidden)
        cur_len *= cfg.upsampling_ratios[idx]

    exit_stage = builder.stage(
        OmniVoiceCodecTailExit(cfg, length=cur_len, precision=precision), prefix="acoustic_decoder"
    )
    waveform = graph.call(exit_stage, hidden)
    program = graph.build({"waveform": waveform})
    return builder.finish(f"codec_tail_{length}", "codec_tail", program, inputs, outputs)
