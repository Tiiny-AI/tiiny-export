"""SDK-free component specs, CraftBuildGroups, and asset extraction for VoxCPM2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import (
    AssetSpec,
    BucketSpec,
    ComponentSpec,
    CraftBuildGroup,
)
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import FSQ_READOUT_FILE, MODELS, VoxCPM2Config


ALL_VOXCPM2_COMPONENTS: tuple[str, ...] = (
    "text_llm_base_lm",
    "text_llm_residual_lm",
    "feat_encoder",
    "dit",
    "audio_vae_encoder",
    "audio_vae_decoder",
)
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.tts.voxcpm2.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve VoxCPM2 per-component SSFP weights/activations (verified default: W8A16)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_VOXCPM2_COMPONENTS,
        attention_components=("text_llm_base_lm", "text_llm_residual_lm", "feat_encoder", "dit"),
        default_weight_bits=8,
        default_act_bits=16,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def component_bucket_specs(cfg: VoxCPM2Config) -> dict[str, tuple[BucketSpec, ...]]:
    """Return canonical Craft bucket specs matching VoxCPM2's six NPU components."""
    return {
        "text_llm_base_lm": tuple(BucketSpec(key=n, params={"seq_len": n}) for n in cfg.input_sequence_lengths),
        "text_llm_residual_lm": tuple(BucketSpec(key=n, params={"seq_len": n}) for n in cfg.input_sequence_lengths),
        "feat_encoder": tuple(
            BucketSpec(key=length, params={"input_sequence_length": length})
            for length in cfg.feat_encoder_sequence_lengths
        ),
        "dit": (BucketSpec(key="__default__"),),
        "audio_vae_encoder": (BucketSpec(key="__default__"),),
        "audio_vae_decoder": (BucketSpec(key="__default__"),),
    }


def build_component_specs(cfg: VoxCPM2Config, *, asset_dir: str = "") -> list[ComponentSpec]:
    """Declare VoxCPM2 NPU Craft components alongside unchanged fsq_readout runtime asset."""
    buckets = component_bucket_specs(cfg)
    specs = [
        ComponentSpec(
            name=name,
            kind="craft",
            export_fn=None,
            buckets=buckets[name],
        )
        for name in ALL_VOXCPM2_COMPONENTS
    ]
    specs.append(
        ComponentSpec(
            name="fsq_readout",
            kind="runtime",
            assets=(AssetSpec(str(Path(asset_dir) / FSQ_READOUT_FILE), FSQ_READOUT_FILE, required=True),),
        )
    )
    return specs


def export_runtime_assets(model_dir: str | Path, output_dir: str | Path) -> tuple[Path, Path]:
    """Extract ``base_lm_token_embedding.safetensors`` and ``fsq_readout.safetensors`` without tracing."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source = Path(model_dir)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((source / "config.json").read_text(encoding="utf-8"))
    scale = int(raw_cfg.get("scalar_quantization_scale", 9))
    if scale <= 0:
        raise ValueError("FSQ scale must be positive")

    st_path = source / "model.safetensors"
    if st_path.is_file():
        with safe_open(str(st_path), framework="pt", device="cpu") as handle:
            read = handle.get_tensor
            emb = read("base_lm.embed_tokens.weight").half().contiguous()
            fsq_w = read("fsq_layer.out_proj.weight")
            fsq_b = read("fsq_layer.out_proj.bias")
            stop_w = read("stop_proj.weight")
            stop_b = read("stop_proj.bias")
            stop_head_w = read("stop_head.weight")
    else:
        pt_path = source / "pytorch_model.bin"
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        state = ckpt.get("state_dict", ckpt)
        emb = state["base_lm.embed_tokens.weight"].half().contiguous()
        fsq_w = state["fsq_layer.out_proj.weight"]
        fsq_b = state["fsq_layer.out_proj.bias"]
        stop_w = state["stop_proj.weight"]
        stop_b = state["stop_proj.bias"]
        stop_head_w = state["stop_head.weight"]

    emb_path = target / "base_lm_token_embedding.safetensors"
    save_file({"weight": emb}, str(emb_path))

    levels = (torch.arange(-scale, scale + 1, dtype=torch.float32) / scale).half().float()
    weight = fsq_w.detach().cpu().half().float()
    bias = fsq_b.detach().cpu().half().float()
    stop_weight = stop_w.detach().cpu().half().float()
    stop_bias = stop_b.detach().cpu().half().float()
    composed = stop_weight @ weight
    fsq_path = target / FSQ_READOUT_FILE
    save_file(
        {
            "project_table": (weight.T[:, None, :] * levels[None, :, None]).reshape(-1, weight.shape[0]).contiguous(),
            "project_bias": bias.contiguous(),
            "eos_table": (composed.T[:, None, :] * levels[None, :, None]).reshape(-1, composed.shape[0]).contiguous(),
            "eos_bias": (stop_weight @ bias + stop_bias).contiguous(),
            "stop_weight": stop_weight.contiguous(),
            "stop_bias": stop_bias.contiguous(),
            "stop_head_weight": stop_head_w.detach().cpu().half().float().contiguous(),
        },
        str(fsq_path),
    )
    return emb_path, fsq_path


def build_groups(
    cfg: VoxCPM2Config,
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
) -> list[CraftBuildGroup]:
    """Build CraftBuildGroup declarations for VoxCPM2's six NPU components."""
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name=name,
            components=(name,),
            export_fn=_export_bundle,
            params={
                "components": (name,),
                "context_length": cfg.context_length,
                "input_sequence_lengths": cfg.input_sequence_lengths,
                "feat_encoder_sequence_lengths": cfg.feat_encoder_sequence_lengths,
                "audio_vae_encoder_patch_chunk_size": cfg.audio_vae_encoder_patch_chunk_size,
                "audio_vae_latent_chunk_size": cfg.audio_vae_latent_chunk_size,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        )
        for name in ALL_VOXCPM2_COMPONENTS
    ]


__all__ = [
    "ALL_VOXCPM2_COMPONENTS",
    "MODELS",
    "build_component_specs",
    "build_groups",
    "component_bucket_specs",
    "export_runtime_assets",
    "quantization_options",
]
