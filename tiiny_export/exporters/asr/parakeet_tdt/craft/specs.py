"""SDK-free Craft component specs and build groups for Parakeet-TDT-0.6B-v3."""

from __future__ import annotations

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import ParakeetTDTConfig, build_cpu_onnx_and_runtime_specs


ALL_PARAKEET_COMPONENTS: tuple[str, ...] = ("encoder", "decoder_joint")
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.asr.parakeet_tdt.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve Parakeet-TDT per-component SSFP weights/activations (verified default: W8A8)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_PARAKEET_COMPONENTS,
        default_weight_bits=8,
        default_act_bits=8,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def build_component_specs(cfg: ParakeetTDTConfig) -> list[ComponentSpec]:
    mel_and_runtime = build_cpu_onnx_and_runtime_specs(cfg)
    mel_spec = [spec for spec in mel_and_runtime if spec.kind == "cpu_onnx"]
    runtime_spec = [spec for spec in mel_and_runtime if spec.kind == "runtime"]
    return [
        *mel_spec,
        ComponentSpec(
            name="encoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(
                BucketSpec(
                    key=bucket.key,
                    params={
                        "mel_width": bucket.mel_width,
                        "duration_seconds": bucket.duration_seconds,
                    },
                )
                for bucket in cfg.buckets
            ),
        ),
        ComponentSpec(
            name="decoder_joint",
            kind="craft",
            export_fn=None,
            buckets=(BucketSpec(key="__default__"),),
        ),
        *runtime_spec,
    ]


def build_groups(
    cfg: ParakeetTDTConfig,
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
) -> list[CraftBuildGroup]:
    mel_widths = tuple(bucket.mel_width for bucket in cfg.buckets)
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name="encoder",
            components=("encoder",),
            export_fn=_export_bundle,
            params={
                "components": ("encoder",),
                "mel_widths": mel_widths,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
        ),
        CraftBuildGroup(
            name="decoder_joint",
            components=("decoder_joint",),
            export_fn=_export_bundle,
            params={
                "components": ("decoder_joint",),
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
        ),
    ]
