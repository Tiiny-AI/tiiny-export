"""Component specs and export topology for ERNIE Image."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ErnieImageConfig:
    model_dir: str
    distilled: bool
    supports_cfg: bool
    default_steps: int
    default_guidance_scale: float
    context_length: int
    input_sequence_length: int
    pe_context_length: int
    pe_input_sequence_lengths: tuple[int, ...]
    image_sizes: tuple[str, ...]
    transformer_input_sizes: tuple[str, ...]
    vae_tile_sizes: tuple[str, ...]
    vae_tile_overlaps: dict[str, int]
    pe_layers: int
    text_encoder_layers: int
    transformer_layers: int
    vae_layers: int
    embeddings: dict[str, str]
    pe_embeddings: dict[str, str]
    vae_scale_factor: int
    transformer_hidden_size: int
    transformer_in_channels: int
    transformer_patch_size: int
    transformer_text_in_dim: int
    transformer_rope_theta: int
    transformer_rope_axes_dim: tuple[int, int, int]
    pe_pad_token_id: int
    pe_max_new_tokens: int


MODELS: dict[str, ErnieImageConfig] = {
    "ernie_image_turbo": ErnieImageConfig(
        model_dir="baidu/ERNIE-Image-Turbo",
        distilled=True,
        supports_cfg=False,
        default_steps=8,
        default_guidance_scale=1.0,
        context_length=512,
        input_sequence_length=256,
        pe_context_length=512,
        pe_input_sequence_lengths=(256, 1),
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
            "512:512": 24,
        },
        pe_layers=26,
        text_encoder_layers=25,
        transformer_layers=36,
        vae_layers=8,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
        pe_embeddings={"token_embedding.safetensors": "pe_token_embedding.safetensors"},
        vae_scale_factor=16,
        transformer_hidden_size=4096,
        transformer_in_channels=128,
        transformer_patch_size=1,
        transformer_text_in_dim=3072,
        transformer_rope_theta=256,
        transformer_rope_axes_dim=(32, 48, 48),
        pe_pad_token_id=11,
        pe_max_new_tokens=2048,
    ),
}


def _parse_size(size: str) -> tuple[int, int]:
    width, height = size.split(":")
    return int(width), int(height)


def _transformer_token_count(image_size: str) -> int:
    width, height = _parse_size(image_size)
    return width * height


def transformer_bucket_for(cfg: ErnieImageConfig, image_size: str) -> str:
    required_tokens = _transformer_token_count(image_size)
    buckets = sorted(cfg.transformer_input_sizes, key=_transformer_token_count)
    for bucket in buckets:
        if _transformer_token_count(bucket) >= required_tokens:
            return bucket
    raise ValueError(f"No transformer input size can cover image size {image_size}")


def max_position_size_for_bucket(cfg: ErnieImageConfig, bucket: str) -> tuple[int, int]:
    widths: list[int] = []
    heights: list[int] = []
    for image_size in cfg.image_sizes:
        if transformer_bucket_for(cfg, image_size) == bucket:
            width, height = _parse_size(image_size)
            widths.append(width)
            heights.append(height)
    if not widths:
        return _parse_size(bucket)
    return max(widths), max(heights)


def vae_latent_size(image_size: str, vae_scale_factor: int = 16) -> tuple[int, int]:
    width, height = _parse_size(image_size)
    return width // vae_scale_factor, height // vae_scale_factor
