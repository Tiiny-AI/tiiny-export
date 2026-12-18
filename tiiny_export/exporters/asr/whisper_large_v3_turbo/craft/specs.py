"""SDK-free Craft component specs, build groups, and runtime assets for Whisper-large-v3-turbo."""

from __future__ import annotations

from pathlib import Path

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import WhisperExportConfig, build_cpu_onnx_specs, decoder_input_sequence_lengths


ALL_WHISPER_COMPONENTS: tuple[str, ...] = ("encoder", "decoder")
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.asr.whisper_large_v3_turbo.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve Whisper per-component SSFP weights/activations (verified default: W8A8)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_WHISPER_COMPONENTS,
        attention_components=ALL_WHISPER_COMPONENTS,
        default_weight_bits=8,
        default_act_bits=8,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def build_component_specs(cfg: WhisperExportConfig) -> list[ComponentSpec]:
    decoder_lengths = decoder_input_sequence_lengths(cfg)
    return [
        *build_cpu_onnx_specs(),
        ComponentSpec(
            name="encoder",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key=cfg.encoder_positions, params={"seq_len": cfg.encoder_positions}),),
        ),
        ComponentSpec(
            name="decoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(BucketSpec(key=seq_len, params={"seq_len": seq_len}) for seq_len in decoder_lengths),
        ),
    ]


def build_groups(
    cfg: WhisperExportConfig,
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
) -> list[CraftBuildGroup]:
    decoder_lengths = decoder_input_sequence_lengths(cfg)
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name="encoder",
            components=("encoder",),
            export_fn=_export_bundle,
            params={
                "components": ("encoder",),
                "encoder_positions": cfg.encoder_positions,
                "cache_length": cfg.decoder_cache_length,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="decoder",
            components=("decoder",),
            export_fn=_export_bundle,
            params={
                "components": ("decoder",),
                "decoder_buckets": decoder_lengths,
                "cache_length": cfg.decoder_cache_length,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        ),
    ]


def export_runtime_assets(model_dir: str | Path, target_dir: str | Path) -> None:
    """Save FP16 token_embedding.safetensors directly from safetensors without ONNX."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    root = Path(model_dir).expanduser().resolve()
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weight: torch.Tensor | None = None
    for sf_path in sorted(root.glob("*.safetensors")):
        with safe_open(str(sf_path), framework="pt", device="cpu") as st:
            if "model.decoder.embed_tokens.weight" in st.keys():
                weight = st.get_tensor("model.decoder.embed_tokens.weight")
                break
    if weight is None:
        raise FileNotFoundError(
            f"Could not find 'model.decoder.embed_tokens.weight' in safetensors under {root}"
        )

    save_file(
        {"weight": weight.detach().to(device="cpu", dtype=torch.float16).contiguous()},
        str(out_dir / "token_embedding.safetensors"),
    )
