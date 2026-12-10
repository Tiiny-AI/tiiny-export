"""Component specs and export topology for Anima."""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.craft.dynamic import ceil_multiple


DEFAULT_MODEL_DIR = "circlestone-labs/Anima"
LOCAL_QWEN_TOKENIZER_DIR = "prompt_tokenizer_qwen"
LOCAL_T5_TOKENIZER_DIR = "prompt_tokenizer_t5"


@dataclass(frozen=True)
class AnimaConfig:
    model_dir: str
    default_steps: int
    default_guidance_scale: float
    context_length: int
    input_sequence_length: int
    image_sizes: tuple[str, ...]
    transformer_input_sizes: tuple[str, ...]
    vae_tile_sizes: tuple[str, ...]
    vae_tile_overlaps: dict[str, int]
    embeddings: dict[str, str]
    vae_scale_factor: int
    patch_size: int
    latent_channels: int


MODELS: dict[str, AnimaConfig] = {
    "anima": AnimaConfig(
        model_dir=DEFAULT_MODEL_DIR,
        default_steps=20,
        default_guidance_scale=4.0,
        context_length=512,
        input_sequence_length=512,
        image_sizes=(
            "512:512",
            "480:640", "640:480",
            "768:640", "640:768",
            "736:416", "416:736",
            "1024:1024",
            "960:1280", "1280:960",
            "1536:864", "864:1536",
            "1536:960", "960:1536",
        ),
        transformer_input_sizes=(
            "512:512",
            "1024:1024",
            "1536:960",
        ),
        vae_tile_sizes=("512:512",),
        vae_tile_overlaps={
            "512:512": 32,
        },
        embeddings={
            "qwen_token_embedding.safetensors": "qwen_token_embedding.safetensors",
            "t5xxl_token_embedding.safetensors": "t5xxl_token_embedding.safetensors",
        },
        vae_scale_factor=8,
        patch_size=2,
        latent_channels=16,
    ),
}


def parse_size(size: str) -> tuple[int, int]:
    width, height = size.split(":")
    return int(width), int(height)


def transformer_token_count(image_size: str) -> int:
    width, height = parse_size(image_size)
    return (width // 16) * (height // 16)


def dynamic_image_capacity(cfg: AnimaConfig) -> int:
    """Single dynamic transformer capacity covering all advertised Anima resolutions."""
    return ceil_multiple(max(transformer_token_count(s) for s in cfg.transformer_input_sizes), 512)


def dynamic_max_position_size(cfg: AnimaConfig) -> tuple[int, int]:
    """Return max (height, width) covering every advertised resolution."""
    return (
        max(parse_size(s)[1] for s in cfg.image_sizes),
        max(parse_size(s)[0] for s in cfg.image_sizes),
    )


def vae_overlap_for(cfg: AnimaConfig, vae_tile_size: str) -> int:
    if vae_tile_size in cfg.vae_tile_overlaps:
        return cfg.vae_tile_overlaps[vae_tile_size]
    width, height = parse_size(vae_tile_size)
    for candidate in (
        f"{width - 1}:{height}",
        f"{width}:{height - 1}",
        f"{width - 1}:{height - 1}",
    ):
        if candidate in cfg.vae_tile_overlaps:
            return cfg.vae_tile_overlaps[candidate]
    raise KeyError(vae_tile_size)
