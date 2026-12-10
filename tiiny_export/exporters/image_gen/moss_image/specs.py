"""Static shape buckets and component topology for MOSS Image Base/SFT."""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_IMAGE_SIZES = (
    "512:512",
    "480:640", "640:480",
    "768:640", "640:768",
    "736:416", "416:736",
    "1024:1024",
    "960:1280", "1280:960",
    "1536:864", "864:1536",
    "1536:960", "960:1536",
)
DEFAULT_VAE_TILE_SIZES = ("256:256", "512:512")
DEFAULT_JOINT_LENGTHS = (2048, 4096, 6144, 8192)


@dataclass(frozen=True)
class MOSSImageConfig:
    model_dir: str
    width: int = 1024
    height: int = 1024
    text_lengths: tuple[int, ...] = (1024,)
    text_prefill_length: int = 1024
    max_text_sequence_length: int = 1024
    weight_bits: int = 8
    image_sizes: tuple[str, ...] = DEFAULT_IMAGE_SIZES
    vae_tile_sizes: tuple[str, ...] = DEFAULT_VAE_TILE_SIZES
    joint_lengths: tuple[int, ...] = DEFAULT_JOINT_LENGTHS

    def __post_init__(self) -> None:
        parse_size(f"{self.width}:{self.height}")
        if not self.image_sizes:
            raise ValueError("image_sizes must contain at least one resolution")
        for size in self.image_sizes:
            parse_size(size)
        if len(set(self.image_sizes)) != len(self.image_sizes):
            raise ValueError("MOSS Image sizes must be unique")
        if not self.vae_tile_sizes or len(set(self.vae_tile_sizes)) != len(self.vae_tile_sizes):
            raise ValueError("vae_tile_sizes must contain unique square pixel sizes")
        tile_edges = []
        for size in self.vae_tile_sizes:
            width, height = parse_size(size)
            if width != height or width % 64:
                raise ValueError("vae_tile_sizes must be square multiples of 64 pixels")
            tile_edges.append(width)
        if tile_edges != sorted(tile_edges):
            raise ValueError("vae_tile_sizes must be sorted by size")
        if f"{self.width}:{self.height}" not in self.image_sizes:
            raise ValueError("The default image size must be one of image_sizes")
        maximum_image = max(parse_size(size)[0] * parse_size(size)[1] // 256 for size in self.image_sizes)
        if not self.text_lengths or any(type(length) is not int or not 0 < length <= self.max_text_sequence_length
                                        for length in self.text_lengths):
            raise ValueError("text_lengths must fit the text encoder cache capacity")
        if tuple(sorted(set(self.text_lengths))) != self.text_lengths:
            raise ValueError("text_lengths must be sorted and unique")
        if (not self.joint_lengths
                or any(type(length) is not int or length <= 0 for length in self.joint_lengths)
                or tuple(sorted(set(self.joint_lengths))) != self.joint_lengths):
            raise ValueError("joint_lengths must contain sorted, unique positive integers")
        if self.joint_lengths[-1] < maximum_image + self.text_lengths[-1]:
            raise ValueError("joint_lengths must cover the largest image and text length")


def parse_size(size: str) -> tuple[int, int]:
    """Parse a pixel WIDTH:HEIGHT bucket; packed latents require multiples of 16."""
    try:
        width, height = (int(value) for value in size.split(":"))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid MOSS Image size: {size!r}; expected WIDTH:HEIGHT") from error
    if width <= 0 or height <= 0 or width % 16 or height % 16:
        raise ValueError(f"MOSS Image size must be positive multiples of 16: {size}")
    return width, height


MODELS: dict[str, MOSSImageConfig] = {
    "moss_image_base": MOSSImageConfig("OpenMOSS-Team/MOSS-Image-Base"),
    "moss_image_sft": MOSSImageConfig("OpenMOSS-Team/MOSS-Image-SFT"),
}
