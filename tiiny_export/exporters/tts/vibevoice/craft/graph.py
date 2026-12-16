"""Craft graph builders for VibeVoice-1.5B components."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    default_cpp_v2_build_options,
    format_graph_name,
)

from ..specs import SPEECH_TOKEN_IDS
from .codec import (
    build_vibevoice_connector,
    build_vibevoice_speech_feedback,
    build_vibevoice_streaming_codec,
)
from .config import VibeVoiceCraftConfig
from .diffusion import build_vibevoice_diffusion_sampler
from .language import build_vibevoice_dual_cfg_language_spec, build_vibevoice_language_spec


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


def build_language_model(
    *,
    cfg: VibeVoiceCraftConfig,
    model_name: str,
    spec: BucketSpec,
    context_length: int,
    quant_bits: dict[str, int],
    cache_hmfp: bool,
) -> CraftGraphSpec:
    if spec.key == "cfg2":
        return build_vibevoice_dual_cfg_language_spec(
            cfg.language,
            component_name="language_model",
            graph_name=format_graph_name(model_name, "language_model", f"{context_length}_cfg2"),
            context_length=context_length,
            checkpoint_prefix="model.language_model",
            speech_token_ids=SPEECH_TOKEN_IDS,
            attention_bits=quant_bits["attention_bits"],
            ffn_bits=quant_bits["ffn_bits"],
            head_bits=quant_bits["head_bits"],
            cache_hmfp=cache_hmfp,
            fp16_attn_layers=(0, 1, 15),
        )
    length = int(spec.params["length"])
    return build_vibevoice_language_spec(
        cfg.language,
        component_name="language_model",
        graph_name=format_graph_name(model_name, "language_model", f"{context_length}_{length}"),
        sequence_length=length,
        context_length=context_length,
        head_mode="speech_tokens",
        has_final_norm=True,
        keep_last_only=True,
        checkpoint_prefix="model.language_model",
        speech_token_ids=SPEECH_TOKEN_IDS,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        cache_hmfp=cache_hmfp,
        fp16_attn_layers=(0, 1, 15),
    )


def build_diffusion_sampler(
    *,
    cfg: VibeVoiceCraftConfig,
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
    cfg: VibeVoiceCraftConfig,
    model_name: str,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built = build_vibevoice_connector(
        cfg.acoustic_vae_dim,
        cfg.language.hidden_size,
        checkpoint_prefix="model.acoustic_connector",
        component="acoustic_connector",
        graph_name=format_graph_name(model_name, "acoustic_connector"),
        bits=quant_bits["bits"],
    )
    return _wrap_static_graph("acoustic_connector", spec, built)


def build_acoustic_encoder(
    *,
    cfg: VibeVoiceCraftConfig,
    model_name: str,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built, _ = build_vibevoice_streaming_codec(
        cfg.acoustic_encoder,
        checkpoint_prefix="model.acoustic_tokenizer.encoder",
        component="acoustic_tokenizer.encoder",
        graph_name=format_graph_name(model_name, "acoustic_tokenizer_encoder"),
        chunk_frames=1,
        bits=quant_bits["bits"],
    )
    return _wrap_static_graph("acoustic_tokenizer.encoder", spec, built)


def build_speech_feedback(
    *,
    cfg: VibeVoiceCraftConfig,
    model_name: str,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built, _ = build_vibevoice_speech_feedback(
        cfg.semantic_encoder,
        hidden_size=cfg.language.hidden_size,
        acoustic_vae_dim=cfg.acoustic_vae_dim,
        component="speech_feedback",
        graph_name=format_graph_name(model_name, "speech_feedback"),
        chunk_frames=1,
        bits=quant_bits["bits"],
    )
    return _wrap_static_graph("speech_feedback", spec, built)


def build_acoustic_decoder(
    *,
    cfg: VibeVoiceCraftConfig,
    model_name: str,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built, _ = build_vibevoice_streaming_codec(
        cfg.acoustic_decoder,
        checkpoint_prefix="model.acoustic_tokenizer.decoder",
        component="acoustic_tokenizer.decoder",
        graph_name=format_graph_name(model_name, "acoustic_tokenizer_decoder"),
        chunk_frames=1,
        bits=quant_bits["bits"],
    )
    return _wrap_static_graph("acoustic_tokenizer.decoder", spec, built)
