"""Craft graph builders for OmniVoice denoiser and DAC codec components."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    default_cpp_v2_build_options,
    format_graph_name,
)

from .codec import OmniVoiceCodecConfig, build_omnivoice_codec_head, build_omnivoice_codec_tail
from .denoiser import (
    NATIVE_ATTENTION_MAX_SEQUENCE_LENGTH,
    OmniVoiceDenoiserConfig,
    build_omnivoice_denoiser,
)


def build_denoiser(
    *,
    model_name: str,
    spec: BucketSpec,
    config: OmniVoiceDenoiserConfig,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    seq_len = int(spec.params["sequence_length"])
    use_flash = seq_len > NATIVE_ATTENTION_MAX_SEQUENCE_LENGTH
    built = build_omnivoice_denoiser(
        config,
        sequence_length=seq_len,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        use_flash_attention=use_flash,
    )
    return CraftGraphSpec(
        component="denoiser",
        bucket=spec.key,
        name=format_graph_name(model_name, "denoiser", spec.key),
        weight_group="denoiser",
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=2 if use_flash else 0),
        inputs=built.inputs,
        outputs=built.outputs,
    )


def build_codec_head(
    *,
    model_name: str,
    spec: BucketSpec,
    config: OmniVoiceCodecConfig,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built = build_omnivoice_codec_head(
        config,
        frames=int(spec.params["frames"]),
        bits=quant_bits["bits"],
        act_bits=quant_bits["act_bits"],
    )
    return CraftGraphSpec(
        component="codec_head",
        bucket=spec.key,
        name=format_graph_name(model_name, "codec_head", spec.key),
        weight_group="codec_head",
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=0),
        inputs=built.inputs,
        outputs=built.outputs,
    )


def build_codec_tail(
    *,
    model_name: str,
    spec: BucketSpec,
    config: OmniVoiceCodecConfig,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built = build_omnivoice_codec_tail(
        config,
        length=int(spec.params["length"]),
        bits=quant_bits["bits"],
        act_bits=quant_bits["act_bits"],
    )
    return CraftGraphSpec(
        component="codec_tail",
        bucket=spec.key,
        name=format_graph_name(model_name, "codec_tail", spec.key),
        weight_group="codec_tail",
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=0),
        inputs=built.inputs,
        outputs=built.outputs,
    )
