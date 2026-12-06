"""Component specs and export topology for Anima."""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_MODEL_DIR = "circlestone-labs/Anima"
LOCAL_QWEN_TOKENIZER_DIR = "prompt_tokenizer_qwen"
LOCAL_T5_TOKENIZER_DIR = "prompt_tokenizer_t5"


@dataclass(frozen=True)
class AnimaConfig:
    model_dir: str
    supports_cfg: bool
    default_steps: int
    default_guidance_scale: float
    context_length: int
    input_sequence_length: int
    image_sizes: tuple[str, ...]
    transformer_input_sizes: tuple[str, ...]
    vae_tile_sizes: tuple[str, ...]
    vae_tile_overlaps: dict[str, int]
    batch_size: int
    text_encoder_layers: int
    transformer_layers: int
    vae_layers: int
    embeddings: dict[str, str]
    vae_scale_factor: int
    patch_size: int
    latent_channels: int


MODELS: dict[str, AnimaConfig] = {
    "anima": AnimaConfig(
        model_dir=DEFAULT_MODEL_DIR,
        supports_cfg=True,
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
        batch_size=1,
        text_encoder_layers=34,
        transformer_layers=28,
        vae_layers=8,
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


def transformer_bucket_for(cfg: AnimaConfig, image_size: str) -> str:
    required_tokens = transformer_token_count(image_size)
    buckets = sorted(cfg.transformer_input_sizes, key=transformer_token_count)
    for bucket in buckets:
        if transformer_token_count(bucket) >= required_tokens:
            return bucket
    raise ValueError(f"No transformer input size can cover image size {image_size}")


def max_position_size_for_bucket(cfg: AnimaConfig, bucket: str) -> tuple[int, int]:
    widths: list[int] = []
    heights: list[int] = []
    for image_size in cfg.image_sizes:
        if transformer_bucket_for(cfg, image_size) == bucket:
            width, height = parse_size(image_size)
            widths.append(width)
            heights.append(height)
    if not widths:
        return parse_size(bucket)
    return max(widths), max(heights)


def vae_tile_area(image_size: str) -> int:
    width, height = parse_size(image_size)
    return width * height


def vae_latent_size(image_size: str, vae_scale_factor: int = 8) -> tuple[int, int]:
    width, height = parse_size(image_size)
    return width // vae_scale_factor, height // vae_scale_factor


def vae_tile_for(cfg: AnimaConfig, image_size: str) -> str:
    tiles = sorted(cfg.vae_tile_sizes, key=vae_tile_area)
    if len(tiles) == 1:
        return tiles[0]
    latent_width, latent_height = vae_latent_size(image_size)
    for tile in tiles:
        tile_latent_width, tile_latent_height = vae_latent_size(tile)
        if latent_width <= tile_latent_width and latent_height <= tile_latent_height:
            return tile
    return tiles[-1]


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
