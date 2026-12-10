"""Component specs and export topology for Z-Image Turbo."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ZImageTurboConfig:
    model_dir: str
    distilled: bool
    default_steps: int
    default_guidance_scale: float
    context_length: int
    image_sizes: tuple[str, ...]
    vae_tile_sizes: tuple[str, ...]
    vae_tile_overlaps: dict[str, int]
    embeddings: dict[str, str]


MODELS: dict[str, ZImageTurboConfig] = {
    "z_image_turbo": ZImageTurboConfig(
        model_dir="Tongyi-MAI/Z-Image-Turbo",
        distilled=True,
        default_steps=8,
        default_guidance_scale=1.0,
        context_length=512,
        image_sizes=(
            "512:512",
            "480:640",
            "640:480",
            "768:640",
            "640:768",
            "736:416",
            "416:736",
            "1024:1024",
            "960:1280",
            "1280:960",
            "1536:864",
            "864:1536",
            "1536:960",
            "960:1536",
        ),
        vae_tile_sizes=("512:512",),
        vae_tile_overlaps={"512:512": 32},
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}


MODELS["z_image"] = replace(
    MODELS["z_image_turbo"],
    model_dir="Tongyi-MAI/Z-Image",
    distilled=False,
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
