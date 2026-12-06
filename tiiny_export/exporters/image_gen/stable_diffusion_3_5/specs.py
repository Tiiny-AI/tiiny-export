"""Component specs and export topology for Stable Diffusion 3.5 Large."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SD35Config:
    model_dir: str
    supports_cfg: bool
    default_steps: int
    default_guidance_scale: float
    clip_sequence_length: int
    t5_sequence_length: int
    image_sizes: tuple[str, ...]
    transformer_input_sizes: tuple[str, ...]
    vae_tile_sizes: tuple[str, ...]
    vae_tile_overlaps: dict[str, int]
    clip_l_layers: int
    clip_g_layers: int
    t5_layers: int
    transformer_layers: int
    vae_layers: int
    embeddings: dict[str, tuple[str, str]]
    clip_l_hidden_size: int
    clip_l_projection_dim: int
    clip_g_hidden_size: int
    clip_g_projection_dim: int
    t5_hidden_size: int
    transformer_joint_attention_dim: int
    transformer_pooled_projection_dim: int
    transformer_in_channels: int
    transformer_out_channels: int
    transformer_patch_size: int
    transformer_caption_projection_dim: int
    transformer_position_embedding_max_size: int
    vae_scale_factor: int
    vae_scaling_factor: float
    vae_shift_factor: float
    vae_latent_channels: int


_SD35_LARGE_SHARED = dict(
    supports_cfg=True,
    clip_sequence_length=77,
    t5_sequence_length=256,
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
    transformer_input_sizes=("512:512", "1024:1024", "1536:960"),
    vae_tile_sizes=("512:512", "768:768"),
    vae_tile_overlaps={"512:512": 16, "768:768": 24},
    clip_l_layers=12,
    clip_g_layers=32,
    t5_layers=24,
    transformer_layers=38,
    vae_layers=8,
    embeddings={
        "clip_l": ("token_embedding.safetensors", "clip_l_token_embedding.safetensors"),
        "clip_g": ("token_embedding.safetensors", "clip_g_token_embedding.safetensors"),
        "t5": ("token_embedding.safetensors", "t5_token_embedding.safetensors"),
        "transformer": (
            "position_embedding.safetensors",
            "transformer_position_embedding.safetensors",
        ),
    },
    clip_l_hidden_size=768,
    clip_l_projection_dim=768,
    clip_g_hidden_size=1280,
    clip_g_projection_dim=1280,
    t5_hidden_size=4096,
    transformer_joint_attention_dim=4096,
    transformer_pooled_projection_dim=2048,
    transformer_in_channels=16,
    transformer_out_channels=16,
    transformer_patch_size=2,
    transformer_caption_projection_dim=2432,
    transformer_position_embedding_max_size=192,
    vae_scale_factor=8,
    vae_scaling_factor=1.5305,
    vae_shift_factor=0.0609,
    vae_latent_channels=16,
)

MODELS: dict[str, SD35Config] = {
    "stable_diffusion_3_5_large": SD35Config(
        model_dir="stabilityai/stable-diffusion-3.5-large",
        default_steps=28,
        default_guidance_scale=4.5,
        **_SD35_LARGE_SHARED,
    ),
    "stable_diffusion_3_5_large_turbo": SD35Config(
        model_dir="stabilityai/stable-diffusion-3.5-large-turbo",
        default_steps=4,
        default_guidance_scale=1,
        **_SD35_LARGE_SHARED,
    ),
}


def parse_size(size: str) -> tuple[int, int]:
    width, height = size.split(":")
    return int(width), int(height)


def transformer_token_count(image_size: str) -> int:
    width, height = parse_size(image_size)
    return (width // 16) * (height // 16)


def transformer_bucket_for(cfg: SD35Config, image_size: str) -> str:
    required_tokens = transformer_token_count(image_size)
    buckets = sorted(cfg.transformer_input_sizes, key=transformer_token_count)
    for bucket in buckets:
        if transformer_token_count(bucket) >= required_tokens:
            return bucket
    raise ValueError(f"No transformer input size can cover image size {image_size}")


def vae_latent_size(image_size: str, vae_scale_factor: int = 8) -> tuple[int, int]:
    width, height = parse_size(image_size)
    return width // vae_scale_factor, height // vae_scale_factor
