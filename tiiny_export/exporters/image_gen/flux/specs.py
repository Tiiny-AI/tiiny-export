"""Component specs and export topology for Flux.2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FluxConfig:
    model_dir: str
    default_steps: int
    default_guidance_scale: float
    context_length: int
    image_sizes: tuple[str, ...]
    transformer_token_buckets: tuple[int, ...]
    vae_decoder_tile_sizes: tuple[str, ...]
    vae_decoder_tile_overlaps: dict[str, int]
    vae_encoder_tile_sizes: tuple[str, ...]
    vae_encoder_tile_overlaps: dict[str, int]
    embedding_length: int
    text_in_dim: int
    embeddings: dict[str, str]


_FLUX_IMAGE_SIZES = (
    "512:512",
    "480:640", "640:480",
    "768:640", "640:768",
    "736:416", "416:736",
    "1024:1024",
    "960:1280", "1280:960",
    "1536:864", "864:1536",
    "1536:960", "960:1536",
)


MODELS: dict[str, FluxConfig] = {
    "flux.2_klein_4b": FluxConfig(
        model_dir="black-forest-labs/FLUX.2-klein-4B",
        default_steps=4,
        default_guidance_scale=1.0,
        context_length=512,
        image_sizes=_FLUX_IMAGE_SIZES,
        transformer_token_buckets=(1024, 4096, 8192, 11520),
        vae_decoder_tile_sizes=("512:512", "768:768"),
        vae_decoder_tile_overlaps={"512:512": 12, "768:768": 16},
        vae_encoder_tile_sizes=("512:512", "768:768"),
        vae_encoder_tile_overlaps={"512:512": 12, "768:768": 16},
        embedding_length=2560,
        text_in_dim=7680,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "flux.2_klein_9b": FluxConfig(
        model_dir="black-forest-labs/FLUX.2-klein-9B",
        default_steps=4,
        default_guidance_scale=1.0,
        context_length=512,
        image_sizes=_FLUX_IMAGE_SIZES,
        transformer_token_buckets=(1024, 4096, 8192, 11520),
        vae_decoder_tile_sizes=("512:512", "768:768"),
        vae_decoder_tile_overlaps={"512:512": 8, "768:768": 12},
        vae_encoder_tile_sizes=("512:512", "768:768"),
        vae_encoder_tile_overlaps={"512:512": 8, "768:768": 12},
        embedding_length=4096,
        text_in_dim=12288,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}


def parse_size(size: str) -> tuple[int, int]:
    width, height = size.split(":")
    return int(width), int(height)


def max_latent_extent(cfg: FluxConfig) -> tuple[int, int]:
    """Largest latent (height, width) token count any advertised resolution needs.

    The runtime picks a transformer bucket by token count only, so a portrait request can be
    served by a landscape bucket and vice versa. Every bucket's RoPE lookup tables must
    therefore cover this extent, not just its own grid.
    """
    return (
        max(parse_size(size)[1] for size in cfg.image_sizes) // 16,
        max(parse_size(size)[0] for size in cfg.image_sizes) // 16,
    )
