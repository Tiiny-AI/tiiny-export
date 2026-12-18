"""SDK-free Craft component specs, build groups, and runtime asset helpers for Fun-ASR-Nano."""

from __future__ import annotations

from pathlib import Path

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import FunASRConfig


ALL_FUNASR_COMPONENTS: tuple[str, ...] = ("audio_encoder", "llm")
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.asr.funasr_nano.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve Fun-ASR-Nano per-component SSFP weights/activations (verified default: W8A8)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_FUNASR_COMPONENTS,
        attention_components=ALL_FUNASR_COMPONENTS,
        default_weight_bits=8,
        default_act_bits=8,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def build_component_specs(cfg: FunASRConfig) -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="audio_encoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(
                BucketSpec(key=seq_len, params={"seq_len": seq_len})
                for seq_len in cfg.audio_encoder_input_sequence_lengths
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
    cfg: FunASRConfig,
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
) -> list[CraftBuildGroup]:
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name="audio_encoder",
            components=("audio_encoder",),
            export_fn=_export_bundle,
            params={
                "components": ("audio_encoder",),
                "encoder_buckets": cfg.audio_encoder_input_sequence_lengths,
                "context_length": cfg.llm_max_sequence_length,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.yaml",),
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
            checkpoint_configs=("Qwen3-0.6B/config.json",),
        ),
    ]


def export_runtime_assets(model_dir: str | Path, target_dir: str | Path) -> None:
    """Extract FP16 token_embedding.safetensors directly from the checkpoint without ONNX."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    root = Path(model_dir).expanduser().resolve()
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "token_embedding.safetensors"

    weight: torch.Tensor | None = None
    pt_path = root / "model.pt"
    if pt_path.is_file():
        loaded = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        if isinstance(loaded, dict) and "state_dict" in loaded:
            loaded = loaded["state_dict"]
        for key in ("llm.model.embed_tokens.weight", "model.embed_tokens.weight"):
            if key in loaded:
                weight = loaded[key]
                break

    if weight is None:
        llm_dir = root / "Qwen3-0.6B"
        for sf_path in sorted(llm_dir.glob("*.safetensors")):
            with safe_open(str(sf_path), framework="pt", device="cpu") as st:
                if "model.embed_tokens.weight" in st.keys():
                    weight = st.get_tensor("model.embed_tokens.weight")
                    break

    if weight is None:
        raise FileNotFoundError(
            f"Could not locate LLM token embedding weight in {pt_path} or {root / 'Qwen3-0.6B'}"
        )

    save_file({"weight": weight.detach().to(device="cpu", dtype=torch.float16).contiguous()}, str(dst))
