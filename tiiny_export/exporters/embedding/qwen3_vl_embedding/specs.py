"""Export specifications for Qwen3-VL Embedding."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen3VLEmbeddingConfig:
    model_dir: str
    context_length: int
    input_sequence_lengths: tuple[int, ...]
    image_sizes: tuple[str, ...]
    vision_layers: int
    llm_layers: int
    embeddings: dict[str, str]
    vision_patch_size: int
    vision_spatial_merge_size: int
    vision_num_position_embeddings: int
    vision_max_pixels: int
    vision_max_visual_tokens: int
    vision_alignment: int
    vision_max_grid_hw: int
    vision_max_source_width: int
    vision_max_source_height: int
    vision_bucket_visual_tokens: tuple[int, ...]


MODELS: dict[str, Qwen3VLEmbeddingConfig] = {
    "qwen3_vl_embedding_8b": Qwen3VLEmbeddingConfig(
        model_dir="Qwen/Qwen3-VL-Embedding-8B",
        context_length=16384,
        input_sequence_lengths=(512,),
        # Runtime selects the smallest capacity bucket that can hold the
        # resized image: 256, 1024, or 1800 visual tokens.
        image_sizes=("512:512", "1024:1024", "1920:960"),
        vision_layers=27,
        llm_layers=36,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        vision_patch_size=16,
        vision_spatial_merge_size=2,
        vision_num_position_embeddings=2304,
        vision_max_pixels=1_843_200,
        vision_max_visual_tokens=1_800,
        vision_alignment=32,
        vision_max_grid_hw=120,
        vision_max_source_width=1920,
        vision_max_source_height=1080,
        vision_bucket_visual_tokens=(256, 1024, 1800),
    ),
    "qwen3_vl_embedding_2b": Qwen3VLEmbeddingConfig(
        model_dir="Qwen/Qwen3-VL-Embedding-2B",
        context_length=16384,
        input_sequence_lengths=(512,),
        image_sizes=("512:512", "1024:1024", "1920:960"),
        vision_layers=24,
        llm_layers=28,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        vision_patch_size=16,
        vision_spatial_merge_size=2,
        vision_num_position_embeddings=2304,
        vision_max_pixels=1_843_200,
        vision_max_visual_tokens=1_800,
        vision_alignment=32,
        vision_max_grid_hw=120,
        vision_max_source_width=1920,
        vision_max_source_height=1080,
        vision_bucket_visual_tokens=(256, 1024, 1800),
    ),
}
