from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.craft.dynamic import ceil_multiple


@dataclass(frozen=True)
class Krea2Config:
    model_dir: str
    supports_cfg: bool
    default_steps: int
    default_guidance_scale: float
    context_length: int
    text_encoder_layers: int
    transformer_layers: int
    vae_layers: int
    image_sizes: tuple[str, ...]
    transformer_input_sizes: tuple[str, ...]
    vae_tile_sizes: tuple[str, ...]
    vae_tile_overlaps: dict[str, int]
    text_encoder_select_layers: tuple[int, ...]
    embeddings: dict[str, str]


MODELS = {
    "krea2_turbo": Krea2Config(
        model_dir="krea/Krea-2-Turbo",
        supports_cfg=False,
        default_steps=8,
        default_guidance_scale=0.0,
        context_length=512,
        text_encoder_layers=36,
        transformer_layers=28,
        vae_layers=8,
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
        text_encoder_select_layers=(2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35),
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    )
}


def parse_size(size: str) -> tuple[int, int]:
    width, height = size.split(":")
    return int(width), int(height)


def transformer_token_count(size: str) -> int:
    width, height = parse_size(size)
    return (width // 16) * (height // 16)


def dynamic_image_capacity(cfg: Krea2Config) -> int:
    """Single dynamic transformer capacity covering all advertised resolutions."""
    return ceil_multiple(max(transformer_token_count(size) for size in cfg.transformer_input_sizes), 512)


def dynamic_bucket_key(cfg: Krea2Config) -> str:
    return f"dynamic_{dynamic_image_capacity(cfg)}"


def max_latent_extent(cfg: Krea2Config) -> tuple[int, int]:
    """Largest latent (height, width) token count any advertised resolution needs.

    The runtime picks a transformer bucket by token count only, so a portrait request can be served by a
    landscape bucket and vice versa. Every bucket's rotary tables must therefore cover this extent, not just
    its own grid.
    """
    return (
        max(parse_size(size)[1] for size in cfg.image_sizes) // 16,
        max(parse_size(size)[0] for size in cfg.image_sizes) // 16,
    )


def transformer_bucket_for(cfg: Krea2Config, size: str) -> str:
    width, height = parse_size(size)
    rope_max_h, rope_max_w = max_latent_extent(cfg)
    if height // 16 > rope_max_h or width // 16 > rope_max_w:
        raise ValueError(
            f"{size} needs a {height // 16}x{width // 16} latent grid, but the exported rotary tables "
            f"cover at most {rope_max_h}x{rope_max_w} (height <= {rope_max_h * 16}, width <= {rope_max_w * 16})"
        )
    required = transformer_token_count(size)
    for bucket in sorted(cfg.transformer_input_sizes, key=transformer_token_count):
        if transformer_token_count(bucket) >= required:
            return bucket
    raise ValueError(f"No transformer bucket covers {size}")


def vae_latent_size(size: str) -> tuple[int, int]:
    width, height = parse_size(size)
    return width // 8, height // 8
