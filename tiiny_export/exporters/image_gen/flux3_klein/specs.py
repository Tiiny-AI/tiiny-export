"""Export specifications for FLUX 3 Image Klein."""

from __future__ import annotations

from dataclasses import dataclass, replace


MODEL_TYPE = "flux.3_image_klein"
RESIDUAL_SCALE = 256.0
SPLIT_MODE_SLOTS = 64
TEXT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
VAE_TILE_SIZES = ("256:256", "320:320", "512:512", "768:768")
BASE_IMAGE_SIZES = (
    "512:512",
    "480:640", "640:480",
    "768:640", "640:768",
    "736:416", "416:736",
    "1024:1024",
    "960:1280", "1280:960",
    "1536:864", "864:1536",
    "1536:960", "960:1536",
)
MAX_REFERENCE_IMAGES = 10
REFERENCE_IMAGE_PIXELS = 1024 * 1024
TEXT_CAPACITY = 1024
OUTPUT_SIZES = tuple(
    dict.fromkeys(
        (
            *BASE_IMAGE_SIZES,
            "2048:2048",
            "2400:1792",
            "1792:2400",
            "2560:1600",
            "1600:2560",
            "2752:1536",
            "1536:2752",
            "4096:4096",
            "4800:3584",
            "3584:4800",
            "5120:3200",
            "3200:5120",
            "5504:3072",
            "3072:5504",
        )
    )
)


def parse_size(size: str) -> tuple[int, int]:
    width, height = map(int, size.split(":"))
    if min(width, height) <= 0 or width % 16 or height % 16:
        raise ValueError(f"FLUX 3 dimensions must be positive multiples of 16: {size}")
    return width, height


def token_count(size: str) -> int:
    width, height = parse_size(size)
    return width * height // 256


IMAGE_CAPACITY = (max(map(token_count, OUTPUT_SIZES)) + 1023) // 1024 * 1024
REFERENCE_CAPACITY = MAX_REFERENCE_IMAGES * REFERENCE_IMAGE_PIXELS // 256
JOINT_CAPACITY = IMAGE_CAPACITY + REFERENCE_CAPACITY + TEXT_CAPACITY


def validate_capacities(values: tuple[int, ...], name: str) -> None:
    if not values or tuple(sorted(set(values))) != values or any(n <= 0 or n % 64 for n in values):
        raise ValueError(f"Split {name} capacities must be increasing positive multiples of 64")


@dataclass(frozen=True)
class Flux3Config:
    model_dir: str = "black-forest-labs/flux-3-image-klein"
    text_tokens: int = 1024
    image_sizes: tuple[str, ...] = BASE_IMAGE_SIZES
    experimental_image_sizes: tuple[str, ...] = tuple(size for size in BASE_IMAGE_SIZES if size != "1024:1024")
    reference_tokens: int = 8192
    encoder_sizes: tuple[str, ...] = VAE_TILE_SIZES
    decoder_sizes: tuple[str, ...] = VAE_TILE_SIZES
    residual_scale: float = RESIDUAL_SCALE
    image_stream_tokens: tuple[int, ...] = (2048, 4096, 6144)
    reference_stream_tokens: tuple[int, ...] = (1024, 2048, 4096, 8192)
    text_stream_tokens: tuple[int, ...] = (320, 640, 1024)
    joint_tokens: tuple[int, ...] = (4096, 8192, 16384)
    output_tokens: tuple[int, ...] = (2048, 4096, 6144)

    def __post_init__(self) -> None:
        validate_capacities(self.image_stream_tokens, "image")
        validate_capacities(self.reference_stream_tokens, "reference")
        validate_capacities(self.text_stream_tokens, "text")
        validate_capacities(self.joint_tokens, "joint")
        validate_capacities(self.output_tokens, "output")
        if self.output_tokens != self.image_stream_tokens:
            raise ValueError("Split output profiles must follow the image profiles")
        if self.image_stream_tokens[-1] < max(token_count(size) for size in self.image_sizes):
            raise ValueError("Split image profiles must cover all declared output sizes")
        if self.text_stream_tokens[-1] < self.text_tokens or self.reference_stream_tokens[-1] < self.reference_tokens:
            raise ValueError("Split stream profiles must cover the declared text and reference budgets")
        if self.joint_tokens[-1] < self.image_stream_tokens[-1] + self.reference_tokens + self.text_tokens:
            raise ValueError("Split joint profiles must cover the largest combined sequence")


MODELS: dict[str, Flux3Config] = {MODEL_TYPE: Flux3Config()}


def declared_sizes(cfg: Flux3Config, capacity: int) -> tuple[str, ...]:
    """Include only sizes covered by the recorded package, including older dynamic packages."""
    return tuple(size for size in dict.fromkeys((*cfg.image_sizes, *OUTPUT_SIZES)) if token_count(size) <= capacity)


def capacity_config(cfg: Flux3Config) -> Flux3Config:
    """One capacity per semantic component covers ten 1K references and 4K aspect presets."""
    return replace(
        cfg,
        text_tokens=TEXT_CAPACITY,
        reference_tokens=REFERENCE_CAPACITY,
        image_sizes=OUTPUT_SIZES,
        experimental_image_sizes=tuple(size for size in OUTPUT_SIZES if size != "1024:1024"),
        image_stream_tokens=(IMAGE_CAPACITY,),
        reference_stream_tokens=(REFERENCE_CAPACITY,),
        text_stream_tokens=(TEXT_CAPACITY,),
        joint_tokens=(JOINT_CAPACITY,),
        output_tokens=(IMAGE_CAPACITY,),
    )
