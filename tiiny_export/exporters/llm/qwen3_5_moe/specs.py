"""Export specifications for Qwen3.5/3.6 MoE."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isqrt
from pathlib import Path

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


@dataclass(frozen=True)
class Qwen3_5MoeConfig(TextLLMExporterConfig):
    # Preserve the generation metadata fallback used by the existing MoE packages.
    generation_transformers_version: str = "4.56.0"
    image_sizes: tuple[str, ...] = ("768:768",)

MODELS: dict[str, Qwen3_5MoeConfig] = {
    "qwen3_5_35b_a3b": Qwen3_5MoeConfig(
        model_dir="Qwen/Qwen3.5-35B-A3B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=40,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_6_35b_a3b": Qwen3_5MoeConfig(
        model_dir="Qwen/Qwen3.6-35B-A3B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=40,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}

def get_vision_metadata(model_dir: str) -> dict[str, int]:
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        raise ValueError("Qwen3.5/3.6 MoE VLM requires a checkpoint with vision_config")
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
        raise ValueError("Qwen3.5/3.6 MoE vision dimensions must be positive")
    if metadata["temporal_patch_size"] != 2:
        raise ValueError("Qwen3.5/3.6 MoE vision export requires temporal_patch_size=2")
    side = isqrt(metadata["num_position_embeddings"])
    if side * side != metadata["num_position_embeddings"]:
        raise ValueError("Qwen3.5/3.6 MoE learned position embeddings must form a square grid")
    if metadata["hidden_size"] % (4 * metadata["num_heads"]):
        raise ValueError("Qwen3.5/3.6 MoE vision head dimension must be divisible by four")
    if metadata["out_hidden_size"] != int(config["text_config"]["hidden_size"]):
        raise ValueError("Vision merger output must match the text embedding width")
    metadata["image_token_id"] = int(config["image_token_id"])
    metadata["vision_start_token_id"] = int(config["vision_start_token_id"])
    return metadata
