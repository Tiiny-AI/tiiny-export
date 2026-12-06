"""Component specs and export topology for Flux.2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FluxConfig:
    model_dir: str
    distilled: bool
    supports_cfg: bool
    default_steps: int
    default_guidance_scale: float
    context_length: int
    input_sequence_length: int
    image_sizes: tuple[str, ...]
    transformer_token_buckets: tuple[int, ...]
    vae_decoder_tile_sizes: tuple[str, ...]
    vae_decoder_tile_overlaps: dict[str, int]
    vae_encoder_tile_sizes: tuple[str, ...]
    vae_encoder_tile_overlaps: dict[str, int]
    text_encoder_layers: int
    transformer_layers: int
    vae_layers: int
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
        distilled=True,
        supports_cfg=False,
        default_steps=4,
        default_guidance_scale=1.0,
        context_length=512,
        input_sequence_length=512,
        image_sizes=_FLUX_IMAGE_SIZES,
        transformer_token_buckets=(1024, 4096, 8192, 11520),
        vae_decoder_tile_sizes=("512:512", "768:768"),
        vae_decoder_tile_overlaps={"512:512": 12, "768:768": 16},
        vae_encoder_tile_sizes=("512:512", "768:768"),
        vae_encoder_tile_overlaps={"512:512": 12, "768:768": 16},
        text_encoder_layers=28,
        transformer_layers=25,
        vae_layers=8,
        embedding_length=2560,
        text_in_dim=7680,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "flux.2_klein_9b": FluxConfig(
        model_dir="black-forest-labs/FLUX.2-klein-9B",
        distilled=True,
        supports_cfg=False,
        default_steps=4,
        default_guidance_scale=1.0,
        context_length=512,
        input_sequence_length=512,
        image_sizes=_FLUX_IMAGE_SIZES,
        transformer_token_buckets=(1024, 4096, 8192, 11520),
        vae_decoder_tile_sizes=("512:512", "768:768"),
        vae_decoder_tile_overlaps={"512:512": 8, "768:768": 12},
        vae_encoder_tile_sizes=("512:512", "768:768"),
        vae_encoder_tile_overlaps={"512:512": 8, "768:768": 12},
        text_encoder_layers=28,
        transformer_layers=32,
        vae_layers=8,
        embedding_length=4096,
        text_in_dim=12288,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}


def parse_size(size: str) -> tuple[int, int]:
    width, height = size.split(":")
    return int(width), int(height)


def transformer_token_count(image_size: str) -> int:
    width, height = parse_size(image_size)
    return (width // 16) * (height // 16)


def transformer_bucket_for(cfg: FluxConfig, image_size: str, reference_tokens: int = 0) -> int:
    required_tokens = transformer_token_count(image_size) + reference_tokens
    for bucket in cfg.transformer_token_buckets:
        if bucket >= required_tokens:
            return bucket
    raise ValueError(f"No FLUX transformer bucket can cover {required_tokens} image tokens")


def vae_tile_area(image_size: str) -> int:
    width, height = parse_size(image_size)
    return width * height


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


def vae_packed_latent_size(image_size: str, vae_scale_factor: int = 8) -> tuple[int, int]:
    width, height = parse_size(image_size)
    return width // (vae_scale_factor * 2), height // (vae_scale_factor * 2)


def vae_decoder_tile_for(cfg: FluxConfig, image_size: str) -> str:
    return _vae_tile_for(cfg.vae_decoder_tile_sizes, image_size)


def vae_encoder_tile_for(cfg: FluxConfig, image_size: str) -> str:
    return _vae_tile_for(cfg.vae_encoder_tile_sizes, image_size)


def _vae_tile_for(tiles_in: tuple[str, ...], image_size: str) -> str:
    tiles = sorted(tiles_in, key=vae_tile_area)
    if len(tiles) == 1:
        return tiles[0]
    latent_width, latent_height = vae_packed_latent_size(image_size)
    for tile in tiles:
        tile_latent_width, tile_latent_height = vae_packed_latent_size(tile)
        if latent_width <= tile_latent_width and latent_height <= tile_latent_height:
            return tile
    return tiles[-1]
