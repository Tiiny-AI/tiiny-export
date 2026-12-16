"""Craft graph builders for VibeVoice-Realtime-0.5B components."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    default_cpp_v2_build_options,
    format_graph_name,
)
from tiiny_export.exporters.tts.vibevoice.craft.codec import (
    build_vibevoice_connector,
    build_vibevoice_streaming_codec,
)
from tiiny_export.exporters.tts.vibevoice.craft.diffusion import build_vibevoice_diffusion_sampler
from tiiny_export.exporters.tts.vibevoice.craft.language import (
    build_vibevoice_dual_cfg_language_spec,
    build_vibevoice_language_spec,
)

from .config import VibeVoiceRealtimeCraftConfig


def _wrap_static_graph(component: str, spec: BucketSpec, built) -> CraftGraphSpec:
    return CraftGraphSpec(
        component=component,
        bucket=spec.key,
        name=built.name,
        weight_group=component,
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=0),
        inputs=built.inputs,
        outputs=built.outputs,
    )


def build_text_model(
    *,
    cfg: VibeVoiceRealtimeCraftConfig,
    model_name: str,
    spec: BucketSpec,
    cache_capacity: int,
    quant_bits: dict[str, int],
    cache_hmfp: bool,
) -> CraftGraphSpec:
    length = int(spec.params["length"])
    return build_vibevoice_language_spec(
        cfg.text_language,
        component_name="text_model",
        graph_name=format_graph_name(model_name, "text_model", f"{cache_capacity}_{length}"),
        sequence_length=length,
        context_length=cache_capacity,
        head_mode="none",
        has_final_norm=False,
        keep_last_only=False,
        checkpoint_prefix="model.language_model",
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        cache_hmfp=cache_hmfp,
    )


def build_tts_model(
    *,
    cfg: VibeVoiceRealtimeCraftConfig,
    model_name: str,
    spec: BucketSpec,
    cache_capacity: int,
    quant_bits: dict[str, int],
    cache_hmfp: bool,
) -> CraftGraphSpec:
    if spec.key == "cfg2":
        return build_vibevoice_dual_cfg_language_spec(
            cfg.tts_language,
            component_name="tts_model",
            graph_name=format_graph_name(model_name, "tts_model", f"{cache_capacity}_cfg2"),
            context_length=cache_capacity,
            head_mode="binary_eos",
            checkpoint_prefix="model.tts_language_model",
            eos_checkpoint_prefix="tts_eos_classifier",
            attention_bits=quant_bits["attention_bits"],
            ffn_bits=quant_bits["ffn_bits"],
            head_bits=quant_bits["head_bits"],
            cache_hmfp=cache_hmfp,
        )
    length = int(spec.params["length"])
    return build_vibevoice_language_spec(
        cfg.tts_language,
        component_name="tts_model",
        graph_name=format_graph_name(model_name, "tts_model", f"{cache_capacity}_{length}"),
        sequence_length=length,
        context_length=cache_capacity,
        head_mode="binary_eos",
        has_final_norm=True,
        keep_last_only=True,
        checkpoint_prefix="model.tts_language_model",
        eos_checkpoint_prefix="tts_eos_classifier",
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        cache_hmfp=cache_hmfp,
    )


def build_diffusion_sampler(
    *,
    cfg: VibeVoiceRealtimeCraftConfig,
    model_name: str,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    steps = int(spec.params["steps"])
    built = build_vibevoice_diffusion_sampler(
        cfg.diffusion,
        steps=steps,
        bits=quant_bits["bits"],
        component="diffusion_sampler",
        graph_name=format_graph_name(model_name, "diffusion_sampler", str(steps)),
    )
    return _wrap_static_graph("diffusion_sampler", spec, built)


def build_acoustic_connector(
    *,
    cfg: VibeVoiceRealtimeCraftConfig,
    model_name: str,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built = build_vibevoice_connector(
        cfg.acoustic_vae_dim,
        cfg.tts_language.hidden_size,
        checkpoint_prefix="model.acoustic_connector",
        component="acoustic_connector",
        graph_name=format_graph_name(model_name, "acoustic_connector"),
        bits=quant_bits["bits"],
    )
    return _wrap_static_graph("acoustic_connector", spec, built)


def build_acoustic_decoder(
    *,
    cfg: VibeVoiceRealtimeCraftConfig,
    model_name: str,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built, _ = build_vibevoice_streaming_codec(
        cfg.acoustic_decoder,
        checkpoint_prefix="model.acoustic_tokenizer.decoder",
        component="acoustic_decoder",
        graph_name=format_graph_name(model_name, "acoustic_decoder"),
        chunk_frames=1,
        bits=quant_bits["bits"],
    )
    return _wrap_static_graph("acoustic_decoder", spec, built)
