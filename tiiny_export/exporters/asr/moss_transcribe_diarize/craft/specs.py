"""SDK-free Craft component specs, build groups, and runtime assets for MOSS-Transcribe-Diarize."""

from __future__ import annotations

from pathlib import Path

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import MossTranscribeDiarizeExportConfig, build_cpu_onnx_specs


ALL_MOSS_COMPONENTS: tuple[str, ...] = ("encoder_transformer", "llm")
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.asr.moss_transcribe_diarize.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve MOSS-Transcribe-Diarize per-component SSFP weights/activations (verified default: W8A8)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_MOSS_COMPONENTS,
        attention_components=ALL_MOSS_COMPONENTS,
        default_weight_bits=8,
        default_act_bits=8,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def build_component_specs(cfg: MossTranscribeDiarizeExportConfig) -> list[ComponentSpec]:
    return [
        *build_cpu_onnx_specs(),
        ComponentSpec(
            name="encoder_transformer",
            kind="craft",
            export_fn=None,
            buckets=tuple(
                BucketSpec(key=seq_len, params={"seq_len": seq_len})
                for seq_len in cfg.encoder_transformer_sequence_lengths
            ),
        ),
        ComponentSpec(
            name="llm",
            kind="craft",
            export_fn=None,
            buckets=tuple(
                BucketSpec(key=seq_len, params={"seq_len": seq_len})
                for seq_len in cfg.llm_input_sequence_lengths
            ),
        ),
    ]


def build_groups(
    cfg: MossTranscribeDiarizeExportConfig,
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
) -> list[CraftBuildGroup]:
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name="encoder_transformer",
            components=("encoder_transformer",),
            export_fn=_export_bundle,
            params={
                "components": ("encoder_transformer",),
                "encoder_buckets": cfg.encoder_transformer_sequence_lengths,
                "context_length": cfg.llm_max_sequence_length,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="llm",
            components=("llm",),
            export_fn=_export_bundle,
            params={
                "components": ("llm",),
                "llm_buckets": cfg.llm_input_sequence_lengths,
                "context_length": cfg.llm_max_sequence_length,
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
            if "model.language_model.embed_tokens.weight" in st.keys():
                weight = st.get_tensor("model.language_model.embed_tokens.weight")
                break
    if weight is None:
        raise FileNotFoundError(
            f"Could not find 'model.language_model.embed_tokens.weight' in safetensors under {root}"
        )

    save_file(
        {"weight": weight.detach().to(device="cpu", dtype=torch.float16).contiguous()},
        str(out_dir / "token_embedding.safetensors"),
    )
