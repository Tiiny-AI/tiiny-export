"""HF checkpoint locations, export capacities, and quantization options for MiniMax H3 Image."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tiiny_export.core.quantization import resolve_weight_groups


RESOLUTION_PRESETS = {
    "512": (
        ("1:1", 512, 512),
        ("3:4", 480, 640),
        ("4:3", 640, 480),
        ("16:10", 768, 480),
        ("10:16", 480, 768),
        ("16:9", 736, 416),
        ("9:16", 416, 736),
    ),
    "1K": (
        ("1:1", 1024, 1024),
        ("3:4", 960, 1280),
        ("4:3", 1280, 960),
        ("16:9", 1536, 864),
        ("9:16", 864, 1536),
        ("16:10", 1536, 960),
        ("10:16", 960, 1536),
    ),
    "2K": (
        ("1:1", 2048, 2048),
        ("4:3", 2400, 1792),
        ("3:4", 1792, 2400),
        ("16:10", 2560, 1600),
        ("10:16", 1600, 2560),
        ("16:9", 2752, 1536),
        ("9:16", 1536, 2752),
    ),
    "4K": (
        ("1:1", 4096, 4096),
        ("4:3", 4736, 3552),
        ("3:4", 3552, 4736),
        ("3:2", 5024, 3360),
        ("2:3", 3360, 5024),
        ("16:9", 5472, 3072),
        ("9:16", 3072, 5472),
        ("21:9", 6272, 2688),
    ),
}
DEFAULT_IMAGE_SIZES = tuple(f"{width}:{height}" for sizes in RESOLUTION_PRESETS.values() for _, width, height in sizes)
DEFAULT_TEXT_SEQUENCE_LENGTH = 1024
VAE_WINDOW_SIZE = 256
VAE_MIN_OVERLAP = 64

MODEL_TYPE = "minimax_h3_image"

TEXT_COMPONENTS = ("text_encoder", "text_encoder_part2", "text_encoder_part3", "text_encoder_part4")
TEXT_CHUNK_TOKENS = 512
DIT_COMPONENTS = ("denoiser", "denoiser_part2", "denoiser_part3", "denoiser_part4", "denoiser_part5")


@dataclass(frozen=True)
class CapacityPolicy:
    dit: tuple[int, ...] = (32768, 65536)
    text: tuple[int, ...] = (24576,)
    vision_patches: int = 6144
    projection_tile: int = 1024
    max_reference_images: int = 16
    max_reference_edge: int = 1536
    max_prompt_tokens: int = 1024
    # Cover all released 1K aspect ratios, not just a 1024-square image.
    max_reference_latent_tokens: int = 1440
    max_reference_vision_tokens: int = 1440
    max_target_tokens: int = 16512

    @property
    def maximum_joint_tokens(self) -> int:
        # The larger text capacity includes image markers and chat-template overhead.
        return self.text[-1] + self.max_reference_images * self.max_reference_latent_tokens + self.max_target_tokens

    def __post_init__(self) -> None:
        for name, values in (("dit", self.dit), ("text", self.text)):
            if not values or len(values) > 2 or tuple(sorted(set(values))) != values:
                raise ValueError(f"{name} requires one or two increasing capacities")
            if any(type(n) is not int or n <= 0 or n % 1024 for n in values):
                raise ValueError(f"{name} capacities must be aligned to the QKV and PostAttention windows")
        required_text = self.max_prompt_tokens + self.max_reference_images * (self.max_reference_vision_tokens + 2)
        if self.text[-1] < required_text or self.dit[-1] < self.maximum_joint_tokens:
            raise ValueError("capacities cannot cover the native multi-reference request budget")
        if self.vision_patches % 256 or self.vision_patches < 4 * self.max_reference_vision_tokens:
            raise ValueError("vision capacity must cover the reference budget with aligned merged outputs")


NATIVE_CAPACITY = CapacityPolicy()


@dataclass(frozen=True)
class MiniMaxH3ImageConfig:
    """Model locations and deployment capacities; all paths may be overridden."""

    model_dir: str = "MiniMaxAI/MiniMax-H3-Image-Diffusers"
    image_sizes: tuple[str, ...] = DEFAULT_IMAGE_SIZES
    text_tokens: int = DEFAULT_TEXT_SEQUENCE_LENGTH
    vae_tile_size: int = VAE_WINDOW_SIZE
    vae_min_overlap: int = VAE_MIN_OVERLAP
    reference_timestep: float = 0.999

    @property
    def text_encoder_dir(self) -> str:
        return str(Path(self.model_dir) / "text_encoder")

    @property
    def processor_dir(self) -> str:
        return str(Path(self.model_dir) / "processor")

    @property
    def vae_dir(self) -> str:
        return str(Path(self.model_dir) / resolve_component_subdir(self.model_dir, "vae"))


def resolve_component_subdir(model_dir: str | Path, name: str) -> str:
    """Prefer ``<name>_diffusers`` for ``transformer`` / ``vae`` when present under ``model_dir``."""
    if name in ("transformer", "vae"):
        diffusers_name = f"{name}_diffusers"
        if (Path(model_dir) / diffusers_name / "config.json").is_file():
            return diffusers_name
    return name


MODELS = {MODEL_TYPE: MiniMaxH3ImageConfig()}


def image_token_count(width: int, height: int) -> int:
    if any(type(side) is not int or side <= 0 or side % 32 for side in (width, height)):
        raise ValueError("image sides must be positive multiples of 32")
    return (width // 32) * (height // 32)


def dit_layer_ranges(num_layers: int = 50) -> tuple[tuple[int, int], ...]:
    """Five nonempty contiguous parts, with entry/exit owned by the first/last."""
    if type(num_layers) is not int or num_layers < 5:
        raise ValueError("five DiT parts require at least five layers")
    size, extra = divmod(num_layers, 5)
    start, ranges = 0, []
    for index in range(5):
        end = start + size + (index < extra)
        ranges.append((start, end))
        start = end
    return tuple(ranges)


def text_layer_ranges(num_layers: int = 50) -> tuple[tuple[int, int], ...]:
    """Four contiguous parts; the first owns all three DeepStack injections."""
    if type(num_layers) is not int or num_layers < 6:
        raise ValueError("four text parts require at least six Qwen layers")
    size = (num_layers + 3) // 4
    start, ranges = 0, []
    for index in range(4):
        count = min(max(3, size) if index == 0 else size, num_layers - start - (3 - index))
        ranges.append((start, start + count))
        start += count
    return tuple(ranges)


def quantization_options(
    *, int8: bool = False, quant_groups: dict[str, Any] | None = None
) -> dict[str, dict[str, int]]:
    """Resolve component defaults, then per-component / attention / FFN weight overrides."""
    overrides = resolve_weight_groups(
        quant_groups,
        allowed=(
            "vision_encoder",
            "text_encoder",
            "refiner",
            "image_projection",
            "denoiser",
            "sensitive",
            "vae",
            "vae_encode",
            "vae_decode",
            "attention",
            "ffn",
        ),
    )
    base = 8 if int8 else 4
    vis_bits = overrides.get("vision_encoder", base)
    te_bits = overrides.get("text_encoder", 8)  # Text SSFP8 is the requested default, independently of DiT.
    proj_bits = overrides.get("image_projection", base)
    den_bits = overrides.get("denoiser", base)
    vae_base = overrides.get("vae", base)
    return {
        "vision_encoder": {
            "bits": vis_bits,
            "attention_bits": overrides.get("attention", vis_bits),
            "ffn_bits": overrides.get("ffn", vis_bits),
        },
        "text_encoder": {
            "bits": te_bits,
            "attention_bits": overrides.get("attention", te_bits),
            "ffn_bits": overrides.get("ffn", te_bits),
            "refiner_bits": overrides.get("refiner", 8),
        },
        "image_projection": {
            "bits": proj_bits,
        },
        "denoiser": {
            "bits": den_bits,
            "attention_bits": overrides.get("attention", den_bits),
            "ffn_bits": overrides.get("ffn", den_bits),
            "sensitive_bits": overrides.get("sensitive", 8),
        },
        "vae_encode": {
            "bits": overrides.get("vae_encode", vae_base),
        },
        "vae_decode": {
            "bits": overrides.get("vae_decode", vae_base),
        },
    }
