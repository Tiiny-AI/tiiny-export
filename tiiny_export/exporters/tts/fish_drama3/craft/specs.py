"""SDK-free topology for the Drama 3 Codebook-MTP tower and streaming codec."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from tiiny_export.core.quantization import resolve_quant_bits
from tiiny_export.exporters.common.component_spec import AssetSpec, BucketSpec, ComponentSpec, CraftBuildGroup
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import (
    CODEC_COMPONENTS,
    INPUT_SEQUENCE_LENGTHS,
    MTP_COMPONENTS,
    TOKENIZER,
    FishDrama3Config,
    resolve_codec_path,
)


_EXPORT = "tiiny_export.exporters.tts.fish_drama3.craft.export"


@dataclass(frozen=True)
class CodebookMTPConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    rotary_dim: int
    vocab_size: int
    num_codebooks: int
    shared_layers: int
    max_position_embeddings: int

    @property
    def residual_layers(self) -> int:
        return self.num_codebooks - 1

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> CodebookMTPConfig:
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        audio = config.get("audio_decoder_config") or {}
        text = config.get("text_config") or {}
        if config.get("model_type") != "fish_omni" or audio.get("decoder_type") != "codebook_mtp_shared":
            raise ValueError("expected a Drama 3 Codebook-MTP checkpoint")
        # attention_qk_norm is deliberately ignored. Fish applies Q/K norm even when this flag is false.
        for name, required in {
            "rotary_interleaved": True,
            "attention_output_gate": True,
            "layernorm_zero_centered_gamma": True,
            "attention_qkv_bias": False,
            "attention_o_bias": False,
            "mtp_use_swa": False,
            "use_moe": False,
            "dropout": 0.0,
        }.items():
            if audio.get(name, required) != required:
                raise ValueError(f"Drama 3 requires audio_decoder_config.{name}={required}")
        if (audio.get("mtp_spec") or {}).get("attention_variant", "full_attention") != "full_attention":
            raise ValueError("expected full_attention in Codebook-MTP")
        if audio["vq_feature_placement"] != "backbone_partial" or audio["vq_backbone_codebooks"] != 1:
            raise ValueError("expected codebook 1 in the backbone and codebooks 2..9 in the first shared layer")
        if (
            audio["n_layer"] != audio["shared_enrichment_layers"]
            or audio["n_layer"] != 4
            or audio["num_codebooks"] != 10
        ):
            raise ValueError("Drama 3 requires four shared layers and ten codebooks")
        if audio["dim"] != text["hidden_size"] or audio.get("text_dim", audio["dim"]) != audio["dim"]:
            raise ValueError("tower and backbone hidden sizes must match")
        start, end = config["semantic_start_token_id"], config["semantic_end_token_id"]
        if not 0 <= start <= end < text["vocab_size"] or end - start + 1 != audio["vocab_size"]:
            raise ValueError("semantic token band must match the codebook vocabulary")
        if start <= config["eos_token_id"] <= end:
            raise ValueError("EOS must be outside the semantic token band")
        if audio["n_local_heads"] < 1 or audio["n_head"] < 1 or audio["n_head"] % audio["n_local_heads"]:
            raise ValueError("invalid Codebook-MTP attention heads")
        rotary_dim = int(audio["head_dim"] * audio["rotary_percent"])
        widths = (audio["dim"], audio["intermediate_size"], audio["head_dim"], audio["vocab_size"])
        if any(width < 64 or width % 64 for width in widths) or rotary_dim != 64 or rotary_dim >= audio["head_dim"]:
            raise ValueError("expected 64-aligned widths and a 64-wide partial RoPE")
        return cls(
            hidden_size=audio["dim"],
            intermediate_size=audio["intermediate_size"],
            num_attention_heads=audio["n_head"],
            num_key_value_heads=audio["n_local_heads"],
            head_dim=audio["head_dim"],
            rms_norm_eps=audio["norm_eps"],
            rope_theta=audio["rope_base"],
            rotary_dim=rotary_dim,
            vocab_size=audio["vocab_size"],
            num_codebooks=audio["num_codebooks"],
            shared_layers=audio["shared_enrichment_layers"],
            # Tower KV grows over time, independently of audio_decoder_config.max_seq_len.
            max_position_embeddings=text["max_position_embeddings"],
        )


def build_component_specs(cfg: FishDrama3Config, *, model_dir: str) -> list[ComponentSpec]:
    specs = [
        ComponentSpec(name=name, kind="craft", buckets=tuple(BucketSpec(key=length) for length in lengths))
        for name, lengths in cfg.buckets.items()
    ]
    tokenizer = Path(model_dir).resolve() / "tokenizer.json"
    specs.append(
        ComponentSpec(name="prompt", kind="runtime", assets=(AssetSpec(str(tokenizer), TOKENIZER, required=True),))
    )
    specs.extend(ComponentSpec(name=name, kind="runtime") for name in ("embedding", "sampling", "generation", "audio"))
    return specs


def build_groups(
    cfg: FishDrama3Config,
    *,
    model_dir: str,
    codec_dir: str | None = None,
    int8: bool = False,
    quant_groups: dict | None = None,
) -> list[CraftBuildGroup]:
    groups = dict(quant_groups or {})
    dense = {key: value for key, value in groups.items() if key != "moe"}
    resolve_quant_bits(int8=int8, quant_groups=dense, moe=False)
    resolve_quant_bits(int8=int8, quant_groups={"moe": groups["moe"]} if "moe" in groups else {}, moe=True)
    common = dict(context_length=cfg.context_length, int8=int8, cache_hmfp=True)
    codec_path = Path(codec_dir).resolve() / "codec.pth" if codec_dir else resolve_codec_path(Path(model_dir).resolve())
    # The codec is a standalone PyTorch file, independent of the LLM index and context.
    stat = codec_path.stat() if codec_path.is_file() else None
    return [
        CraftBuildGroup(
            name="llm",
            components=("llm",),
            export_fn=make_craft_bundle_exporter(_EXPORT),
            params=dict(
                **common, input_sequence_lengths=INPUT_SEQUENCE_LENGTHS, expected_num_layers=40, quant_groups=groups
            ),
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="mtp",
            components=MTP_COMPONENTS,
            export_fn=make_craft_bundle_exporter(_EXPORT, "export_mtp_bundle"),
            params=dict(**common, quant_groups=dense),
            checkpoint_configs=("config.json",),
        ),
        CraftBuildGroup(
            name="codec",
            components=CODEC_COMPONENTS,
            export_fn=make_craft_bundle_exporter(_EXPORT, "export_codec_bundle"),
            params=dict(
                codec_path=str(codec_path), codec_checkpoint=(stat.st_size, stat.st_mtime_ns) if stat else None
            ),
        ),
    ]
