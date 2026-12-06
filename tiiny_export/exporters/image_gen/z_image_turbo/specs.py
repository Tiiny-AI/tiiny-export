"""Component specs and export topology for Z-Image Turbo."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ZImageTurboConfig:
    model_dir: str
    distilled: bool
    supports_cfg: bool
    default_steps: int
    default_guidance_scale: float
    context_length: int
    image_sizes: tuple[str, ...]
    transformer_input_sizes: tuple[str, ...]
    vae_tile_sizes: tuple[str, ...]
    vae_tile_overlaps: dict[str, int]
    text_encoder_layers: int
    transformer_layers: int
    vae_layers: int
    embeddings: dict[str, str]


MODELS: dict[str, ZImageTurboConfig] = {
    "z_image_turbo": ZImageTurboConfig(
        model_dir="Tongyi-MAI/Z-Image-Turbo",
        distilled=True,
        supports_cfg=False,
        default_steps=8,
        default_guidance_scale=1.0,
        context_length=512,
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
        vae_tile_sizes=("512:512",),
        vae_tile_overlaps={"512:512": 32},
        text_encoder_layers=36,
        transformer_layers=30,
        vae_layers=8,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}


MODELS["z_image"] = replace(
    MODELS["z_image_turbo"],
    model_dir="Tongyi-MAI/Z-Image",
    distilled=False,
    supports_cfg=True,
    default_steps=50,
    default_guidance_scale=5.0,
)


def parse_size(size: str) -> tuple[int, int]:
    width, height = size.split(":")
    return int(width), int(height)


def transformer_token_count(image_size: str) -> int:
    width, height = parse_size(image_size)
    token_count = (width // 16) * (height // 16)
    padding = (-token_count) % 32
    return token_count + padding


def max_latent_extent(cfg: ZImageTurboConfig) -> tuple[int, int]:
    # Token-capacity buckets also serve other aspect ratios, including portrait requests.
    return (
        max(parse_size(size)[1] for size in cfg.image_sizes) // 16,
        max(parse_size(size)[0] for size in cfg.image_sizes) // 16,
    )


def transformer_bucket_for(cfg: ZImageTurboConfig, image_size: str) -> str:
    width, height = parse_size(image_size)
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        raise ValueError(f"Z-Image resolution must be positive and divisible by 16: {image_size}")
    rope_max_h, rope_max_w = max_latent_extent(cfg)
    if height // 16 > rope_max_h or width // 16 > rope_max_w:
        raise ValueError(f"Z-Image resolution {image_size} exceeds the exported RoPE extent {rope_max_w}x{rope_max_h}")
    required_tokens = transformer_token_count(image_size)
    buckets = sorted(cfg.transformer_input_sizes, key=transformer_token_count)
    for bucket in buckets:
        if transformer_token_count(bucket) >= required_tokens:
            return bucket
    raise ValueError(f"No transformer input size can cover image size {image_size}")


def vae_tile_area(image_size: str) -> int:
    width, height = parse_size(image_size)
    return width * height


def vae_latent_size(image_size: str, vae_scale_factor: int = 8) -> tuple[int, int]:
    width, height = parse_size(image_size)
    latent_width = 2 * (width // (vae_scale_factor * 2))
    latent_height = 2 * (height // (vae_scale_factor * 2))
    return latent_width, latent_height


def vae_tile_for(cfg: ZImageTurboConfig, image_size: str) -> str:
    tiles = sorted(cfg.vae_tile_sizes, key=vae_tile_area)
    if len(tiles) == 1:
        return tiles[0]
    latent_width, latent_height = vae_latent_size(image_size)
    max_tile_width, max_tile_height = vae_latent_size(tiles[-1])
    if latent_width <= max_tile_width and latent_height <= max_tile_height:
        return tiles[0]
    return tiles[-1]
