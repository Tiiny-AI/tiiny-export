"""Component specs and fixed-shape topology for HiDream-O1-Image Dev."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HiDreamO1Config:
    model_dir: str
    text_sequence_length: int
    image_token_capacity: int
    image_token_buckets: tuple[int, ...]
    patch_size: int
    hidden_size: int
    head_dim: int
    timestep_frequency_dim: int
    transformer_layers: int
    vision_layers: int
    vision_patch_size: int
    vision_temporal_patch_size: int
    vision_spatial_merge_size: int
    vision_num_position_embeddings: int
    vision_patch_token_capacity: int
    reference_image_token_capacity: int
    reference_image_token_buckets: tuple[tuple[int, int], ...]
    image_sizes: tuple[str, ...]
    embeddings: dict[str, str]
    max_reference_images: int = 10

    @property
    def reference_prefix_capacity(self) -> int:
        # Keep a separate text budget alongside up to max_reference_images VLM image slots,
        # aligned to 512 so cached prefill needs no padding and retains special-token headroom.
        visual_tokens = self.max_reference_images * (
            self.vision_patch_token_capacity // self.vision_spatial_merge_size ** 2
        )
        return ((self.text_sequence_length + visual_tokens + 511) // 512) * 512


MODELS: dict[str, HiDreamO1Config] = {
    "hidream_o1_image_dev": HiDreamO1Config(
        model_dir="HiDream-ai/HiDream-O1-Image-Dev",
        text_sequence_length=1024,
        image_token_capacity=4224,
        image_token_buckets=(256, 1024, 4224),
        patch_size=32,
        hidden_size=4096,
        head_dim=128,
        timestep_frequency_dim=256,
        transformer_layers=36,
        vision_layers=27,
        vision_patch_size=16,
        vision_temporal_patch_size=2,
        vision_spatial_merge_size=2,
        vision_num_position_embeddings=2304,
        vision_patch_token_capacity=576,
        reference_image_token_capacity=10240,
        reference_image_token_buckets=((256, 256), (1024, 1024), (4224, 10240)),
        max_reference_images=10,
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
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}


def parse_size(size: str) -> tuple[int, int]:
    width, height = size.split(":")
    return int(width), int(height)


def image_token_count(cfg: HiDreamO1Config, image_size: str) -> int:
    width, height = parse_size(image_size)
    if width % cfg.patch_size or height % cfg.patch_size:
        raise ValueError(f"HiDream resolution must be divisible by {cfg.patch_size}: {image_size}")
    return (width // cfg.patch_size) * (height // cfg.patch_size)
