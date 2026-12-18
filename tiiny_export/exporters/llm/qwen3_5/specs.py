"""Export specifications for Qwen3.5."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isqrt
from pathlib import Path

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


@dataclass(frozen=True)
class Qwen3_5Config(TextLLMExporterConfig):
    # Dense checkpoints 2B / 4B / 9B do not ship a generation_config.json, so the
    # exporter generates one; this is the version stamped into it.
    generation_transformers_version: str = "4.56.0"
    image_sizes: tuple[str, ...] = ("768:768",)
    mtp_num_draft_tokens: int = 0
    mtp_sequence_lengths: tuple[int, ...] = ()

    @property
    def mtp_enabled(self) -> bool:
        return self.mtp_num_draft_tokens > 0

    @property
    def verify_sequence_length(self) -> int | None:
        return self.mtp_num_draft_tokens + 1 if self.mtp_enabled else None

MODELS: dict[str, Qwen3_5Config] = {
    "qwen3_5_0.8b": Qwen3_5Config(
        model_dir="Qwen/Qwen3.5-0.8B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=24,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_5_2b": Qwen3_5Config(
        model_dir="Qwen/Qwen3.5-2B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=24,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_5_4b": Qwen3_5Config(
        model_dir="Qwen/Qwen3.5-4B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=32,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_5_9b": Qwen3_5Config(
        model_dir="Qwen/Qwen3.5-9B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=32,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "qwen3_5_9b_mtp": Qwen3_5Config(
        model_dir="Qwen/Qwen3.5-9B",
        context_length=65536,
        input_sequence_lengths=(256, 5, 1),
        llm_layers=32,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        mtp_num_draft_tokens=4,
        mtp_sequence_lengths=(256, 4, 1),
    ),
    "qwen3_5_27b": Qwen3_5Config(
        model_dir="Qwen/Qwen3.5-27B",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=64,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}

def get_vision_metadata(model_dir: str) -> dict[str, int]:
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        raise ValueError("Qwen3.5 VLM requires a checkpoint with vision_config")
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
        raise ValueError("Qwen3.5 vision dimensions must be positive")
    if metadata["temporal_patch_size"] != 2:
        raise ValueError("Qwen3.5 vision export requires temporal_patch_size=2")
    side = isqrt(metadata["num_position_embeddings"])
    if side * side != metadata["num_position_embeddings"]:
        raise ValueError("Qwen3.5 learned position embeddings must form a square grid")
    if metadata["hidden_size"] % (4 * metadata["num_heads"]):
        raise ValueError("Qwen3.5 vision head dimension must be divisible by four")
    if metadata["out_hidden_size"] != int(config["text_config"]["hidden_size"]):
        raise ValueError("Vision merger output must match the text embedding width")
    metadata["image_token_id"] = int(config["image_token_id"])
    metadata["vision_start_token_id"] = int(config["vision_start_token_id"])
    return metadata
