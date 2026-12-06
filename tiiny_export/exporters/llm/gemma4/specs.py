"""Export specifications for Gemma 4."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


@dataclass(frozen=True)
class Gemma4Config(TextLLMExporterConfig):
    sliding_window: int

MODELS: dict[str, Gemma4Config] = {
    "gemma4_26b_a4b": Gemma4Config(
        model_dir="google/gemma-4-26B-A4B-it",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=30,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        sliding_window=1024,
    ),
    "gemma4_31b": Gemma4Config(
        model_dir="google/gemma-4-31B-it",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=60,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        sliding_window=1024,
    ),
    "gemma4_12b": Gemma4Config(
        model_dir="google/gemma-4-12B-it",
        context_length=65536,
        input_sequence_lengths=(256, 1),
        llm_layers=48,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        sliding_window=1024,
    ),
}

def get_vision_metadata(model_dir: str, max_soft_tokens: int = 140) -> dict:
    config = json.loads((Path(model_dir) / "config.json").read_text())
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        raise ValueError("Gemma 4 vision export requires a checkpoint with vision_config")
    if max_soft_tokens != 140:
        raise ValueError("The single-prefill vision profile uses 140 soft tokens")
    unified = vision.get("model_type") == "gemma4_unified_vision"
    if not unified and vision["head_dim"] not in (64, 72):
        raise ValueError("Gemma4 vision supports head_dim 64 or 72")
    patch_count = max_soft_tokens if unified else max_soft_tokens * vision["pooling_kernel_size"] ** 2
    align = 128 if unified else 64
    metadata = {
        "max_soft_tokens": max_soft_tokens,
        "patch_capacity": (patch_count + align - 1) // align * align,
        "output_capacity": (max_soft_tokens + align - 1) // align * align,
        "architecture": "unified" if unified else "encoder",
        "patch_size": vision["patch_size"] * (vision["pooling_kernel_size"] if unified else 1),
        "num_hidden_layers": vision.get("num_hidden_layers", 0),
        "pooling_kernel_size": vision["pooling_kernel_size"],
        "image_token_id": config["image_token_id"],
        "pad_token_id": config["text_config"]["pad_token_id"],
        "embedding_len": config["text_config"]["hidden_size"],
        "bidirectional_attention": config["text_config"].get("use_bidirectional_attention") == "vision",
    }
    if not unified:
        metadata.update(
            head_dim=vision["head_dim"],
            aligned_head_dim=(vision["head_dim"] + 63) // 64 * 64,
            standardize=vision["standardize"],
            rope_theta=vision["rope_parameters"]["rope_theta"],
        )
    return metadata
