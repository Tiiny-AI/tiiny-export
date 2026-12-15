"""Craft graph builders for VoxCPM2 components."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    default_cpp_v2_build_options,
    format_graph_name,
)

from ..specs import VoxCPM2Config
from .audio_vae import build_voxcpm2_vae_decoder, build_voxcpm2_vae_encoder
from .config import VoxCPM2CraftConfig
from .local_modules import build_voxcpm2_dit, build_voxcpm2_feat_encoder
from .minicpm import build_voxcpm2_base_lm_spec, build_voxcpm2_residual_lm_spec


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


def build_base_lm(
    *,
    model_name: str,
    cfg: VoxCPM2Config,
    craft_cfg: VoxCPM2CraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
    cache_hmfp: bool,
) -> CraftGraphSpec:
    seq_len = int(spec.params["seq_len"])
    return build_voxcpm2_base_lm_spec(
        craft_cfg.base_lm,
        fsq_latent_dim=craft_cfg.fsq_latent_dim,
        graph_name=format_graph_name(model_name, "minicpm_base_lm", f"{cfg.context_length}_{seq_len}"),
        sequence_length=seq_len,
        context_length=cfg.context_length,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        cache_hmfp=cache_hmfp,
    )


def build_residual_lm(
    *,
    model_name: str,
    cfg: VoxCPM2Config,
    craft_cfg: VoxCPM2CraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
    cache_hmfp: bool,
) -> CraftGraphSpec:
    seq_len = int(spec.params["seq_len"])
    return build_voxcpm2_residual_lm_spec(
        craft_cfg.residual_lm,
        graph_name=format_graph_name(model_name, "minicpm_residual_lm", f"{cfg.context_length}_{seq_len}"),
        sequence_length=seq_len,
        context_length=cfg.context_length,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        cache_hmfp=cache_hmfp,
    )


def build_feat_encoder(
    *,
    model_name: str,
    craft_cfg: VoxCPM2CraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    patch_count = int(spec.params["input_sequence_length"])
    built = build_voxcpm2_feat_encoder(
        craft_cfg,
        patch_count=patch_count,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        graph_name=format_graph_name(model_name, "feat_encoder", str(patch_count)),
    )
    return _wrap_static_graph("feat_encoder", spec, built)


def build_dit(
    *,
    model_name: str,
    craft_cfg: VoxCPM2CraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built = build_voxcpm2_dit(
        craft_cfg,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        graph_name=format_graph_name(model_name, "dit_10step"),
    )
    return _wrap_static_graph("dit", spec, built)


def build_audio_vae_encoder(
    *,
    model_name: str,
    cfg: VoxCPM2Config,
    craft_cfg: VoxCPM2CraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built = build_voxcpm2_vae_encoder(
        craft_cfg.audio_vae,
        head_bits=quant_bits["bits"],
        patch_size=craft_cfg.patch_size,
        patch_chunk_size=cfg.audio_vae_encoder_patch_chunk_size,
        graph_name=format_graph_name(model_name, "audiovae_encoder", str(cfg.audio_vae_encoder_patch_chunk_size)),
    )
    return _wrap_static_graph("audio_vae_encoder", spec, built)


def build_audio_vae_decoder(
    *,
    model_name: str,
    cfg: VoxCPM2Config,
    craft_cfg: VoxCPM2CraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built = build_voxcpm2_vae_decoder(
        craft_cfg.audio_vae,
        head_bits=quant_bits["bits"],
        latent_chunk_size=cfg.audio_vae_latent_chunk_size,
        graph_name=format_graph_name(model_name, "audiovae_decoder", str(cfg.audio_vae_latent_chunk_size)),
    )
    return _wrap_static_graph("audio_vae_decoder", spec, built)
