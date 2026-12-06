"""Component specs and fixed-shape topology for Qwen-Image 2.1.

Components, all compiled for XH2a:

======================  =========================================================
``text_encoder``        Qwen3-VL plus DiT txt_in, 512-token chunks and 8192-row cache
``vision``              the Qwen3-VL ViT, one patch-capacity bucket per graph
``vae_decoder`` / ``vae_encoder``   the Wan-style causal 3-D autoencoder, one tile bucket
``transformer_prefix_*`` / ``transformer_target_image``  shared condition cache and target graphs
======================  =========================================================

Text-only and image-conditioned generation share the prefix-cache and target-only DiT graphs.

The two towers live in the same checkpoint (``text_encoder/`` holds ``model.language_model.*`` and
``model.visual.*``), so both specs point at the same directory. The VAE has its own.

Every shape here is fixed at compile time. Vision buckets are patch capacities and require padding masks (see
``wrappers/replacements/vision.py``). The DiT target graphs cover requested latent token counts;
the decoder reuses one fixed tile at all resolutions.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from tiiny_export.exporters.common.craft.dynamic import ceil_multiple


DIT_PREFIX_CAPACITY = 17024  # 4 Mi-pixels / 16² latent rows plus 640 text rows
DIT_TARGET_PROFILES = (
    ("512:512", 1024),
    ("1024:1024", 4096),
    ("1536:960", 5760),
    ("2112:2048", 16896),  # Nominal 132x128 latent grid; runtime supplies each 2K image's actual RoPE.
)


@dataclass(frozen=True)
class QwenImage21Config:
    model_dir: str
    distilled: bool
    supports_cfg: bool
    default_steps: int
    default_guidance_scale: float
    input_sequence_length: int
    max_sequence_length: int
    vision_grids: tuple[tuple[int, int], ...]
    vision_max_grid_hw: int
    image_sizes: tuple[str, ...]
    target_profiles: tuple[tuple[str, int], ...]
    vae_tile_size: int
    text_encoder_layers: int
    vision_layers: int
    transformer_layers: int
    vae_layers: int
    embeddings: dict[str, str]


MODELS: dict[str, QwenImage21Config] = {
    "qwen_image_2.1": QwenImage21Config(
        model_dir="Qwen/Qwen3-Image-2.1",
        distilled=False,
        supports_cfg=True,
        default_steps=40,
        default_guidance_scale=1.0,
        # One prompt bucket. The text tower runs once per request, so a second bucket would only buy a
        # marginal saving on short prompts. DiT text prefill also uses 512-token chunks.
        input_sequence_length=512,
        max_sequence_length=8192,
        # One flattened patch-capacity bucket for ~1024² condition images. The grid dimensions only
        # determine capacity; CPU position inputs carry the actual aspect ratio. A 128-patch rotary
        # side supports condition images up to 2048 pixels wide (4:1 at 1024² area).
        vision_grids=((68, 64),),
        vision_max_grid_hw=128,
        # Recommended output geometries. Several 2K sizes share one 16896-token target graph.
        image_sizes=(
            "512:512",
            "480:640", "640:480",
            "768:480", "480:768",
            "736:416", "416:736",
            "1024:1024",
            "960:1280", "1280:960",
            "1536:864", "864:1536",
            "1536:960", "960:1536",
            "2048:2048",
            "2400:1792", "1792:2400",
            "2560:1600", "1600:2560",
            "2752:1536", "1536:2752",
        ),
        target_profiles=DIT_TARGET_PROFILES,
        vae_tile_size=512,
        text_encoder_layers=36,
        vision_layers=27,
        transformer_layers=32,
        vae_layers=8,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}


def parse_size(size: str) -> tuple[int, int]:
    width, height = size.split(":")
    return int(width), int(height)


def latent_token_count(cfg: QwenImage21Config, size: str) -> int:
    """DiT sequence length for one output resolution: the VAE compresses 16x spatially and 2.1 does not patch."""
    width, height = parse_size(size)
    if width % 16 or height % 16:
        raise ValueError(f"output resolution must be a multiple of the VAE's 16x compression: {size}")
    return (width // 16) * (height // 16)


def component_dir_name(name: str) -> str:
    """Work-directory suffix for a component. Matches the sibling exporters' hyphenation."""
    return {"text_encoder": "text-encoder", "vae_decoder": "vae-decoder", "vae_encoder": "vae-encoder"}.get(
        name, name.replace("_", "-")
    )


def dynamic_target_capacity(cfg: QwenImage21Config) -> int:
    """Single dynamic target capacity covering all advertised Qwen-Image 2.1 resolutions."""
    return ceil_multiple(max(capacity for _, capacity in cfg.target_profiles), 512)


def model_dir_for(cfg: QwenImage21Config) -> str:
    return os.path.abspath(cfg.model_dir)
