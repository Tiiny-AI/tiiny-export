"""Export specifications for Qwen4-MoE (Qwen4-35B-A3B)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isqrt
from pathlib import Path

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


@dataclass(frozen=True)
class Qwen4MoeConfig(TextLLMExporterConfig):
    generation_transformers_version: str = "5.26.0"
    image_sizes: tuple[str, ...] = ("768:768",)
    ple_quant_group_size: int = 32


MODELS: dict[str, Qwen4MoeConfig] = {
    "qwen4_35b_a3b": Qwen4MoeConfig(
        model_dir="Qwen/Qwen4-35B-A3B",
        context_length=131072,
        input_sequence_lengths=(256, 1),
        llm_layers=40,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen4_35b_a3b_256k": Qwen4MoeConfig(
        model_dir="Qwen/Qwen4-35B-A3B",
        context_length=262144,
        input_sequence_lengths=(256, 1),
        llm_layers=40,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}


def get_vision_metadata(model_dir: str) -> dict[str, int] | None:
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    if bool(config.get("language_model_only", False)):
        return None
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        return None
    metadata = {
        name: int(vision[name])
        for name in (
            "depth",
            "hidden_size",
            "num_heads",
            "patch_size",
            "temporal_patch_size",
            "in_channels",
            "spatial_merge_size",
            "num_position_embeddings",
            "out_hidden_size",
        )
    }
    if any(value <= 0 for value in metadata.values()):
        raise ValueError("Qwen4-MoE vision dimensions must be positive")
    if metadata["temporal_patch_size"] != 2:
        raise ValueError("Qwen4-MoE vision export requires temporal_patch_size=2")
    side = isqrt(metadata["num_position_embeddings"])
    if side * side != metadata["num_position_embeddings"]:
        raise ValueError("Qwen4-MoE learned position embeddings must form a square grid")
    if metadata["hidden_size"] % (4 * metadata["num_heads"]):
        raise ValueError("Qwen4-MoE vision head dimension must be divisible by four")
    if metadata["out_hidden_size"] != int(config["text_config"]["hidden_size"]):
        raise ValueError("Vision merger output must match the text embedding width")
    metadata["image_token_id"] = int(config["image_token_id"])
    metadata["vision_start_token_id"] = int(config["vision_start_token_id"])
    return metadata
