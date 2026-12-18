"""SDK-free Craft component specs, build groups, and runtime assets for Qwen3-ASR."""

from __future__ import annotations

import shutil
from pathlib import Path

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import Qwen3ASRConfig


ALL_QWEN3_ASR_COMPONENTS: tuple[str, ...] = ("encoder", "llm")
_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.asr.qwen3_asr.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve Qwen3-ASR per-component SSFP weights/activations (verified default: W8A8)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_QWEN3_ASR_COMPONENTS,
        attention_components=ALL_QWEN3_ASR_COMPONENTS,
        default_weight_bits=8,
        default_act_bits=8,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def build_component_specs(cfg: Qwen3ASRConfig) -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="encoder",
            kind="craft",
            export_fn=None,
            buckets=tuple(
                BucketSpec(key=seq_len, params={"seq_len": seq_len})
                for seq_len in cfg.encoder_input_sequence_lengths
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
    cfg: Qwen3ASRConfig,
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict | None = None,
) -> list[CraftBuildGroup]:
    forced_aligner = cfg.llm_num_logits_to_keep == 0
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    return [
        CraftBuildGroup(
            name="encoder",
            components=("encoder",),
            export_fn=_export_bundle,
            params={
                "components": ("encoder",),
                "encoder_buckets": cfg.encoder_input_sequence_lengths,
                "context_length": cfg.llm_max_sequence_length,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
                "forced_aligner": forced_aligner,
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
                "forced_aligner": forced_aligner,
            },
            checkpoint_configs=("config.json",),
        ),
    ]


def export_runtime_assets(model_dir: str | Path, target_dir: str | Path) -> None:
    """Save FP16 token_embedding.safetensors directly from safetensors and copy korean_dict_jieba.dict."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    root = Path(model_dir).expanduser().resolve()
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weight: torch.Tensor | None = None
    for sf_path in sorted(root.glob("*.safetensors")):
        with safe_open(str(sf_path), framework="pt", device="cpu") as st:
            if "thinker.model.embed_tokens.weight" in st.keys():
                weight = st.get_tensor("thinker.model.embed_tokens.weight")
                break
    if weight is None:
        raise FileNotFoundError(
            f"Could not find 'thinker.model.embed_tokens.weight' in safetensors under {root}"
        )

    save_file(
        {"weight": weight.detach().to(device="cpu", dtype=torch.float16).contiguous()},
        str(out_dir / "token_embedding.safetensors"),
    )

    korean_dict = Path(__file__).resolve().parent.parent / "assets" / "korean_dict_jieba.dict"
    shutil.copy2(korean_dict, out_dir / "korean_dict_jieba.dict")
