"""Muse Glimmer 1.5 export profiles."""

import re
from dataclasses import dataclass

from tiiny_export.exporters.common.text_exporter import TextLLMExporterConfig


TAPS = (1, 13, 25, 37, 49)
SHORT = (2, 3, 4, 6, 8)
ROLLING = (2, 4, 8)
DRAFT_BUCKETS = {
    "draft_prefill": (128, 192, 256),
    "verify": SHORT,
    "rolling": ROLLING,
    "repair": SHORT,
    "rank": SHORT,
    "shortlist": (7,),
}
DEFAULT_CONTEXT = 64 * 1024
MAX_CONTEXT = 256 * 1024


def parse_context(value: str | int) -> int:
    match = re.fullmatch(r"([0-9]+)([kK]?)", str(value).strip())
    if match:
        length = int(match[1]) * (1024 if match[2] else 1)
        # Local attention sees a window plus the remaining rows of a prefill block.
        if 2048 + 256 - 1 <= length <= MAX_CONTEXT and length % 64 == 0:
            return length
    raise ValueError("Muse context must be a multiple of 64 tokens from 2304 to 256K, e.g. 65536 or 128K")


def parse_vision_patch_capacity(value: str | int | None) -> int | None:
    if value is None:
        return None
    cap = int(str(value).strip())
    if cap < 1024 or cap > 4096 or cap % 256 != 0:
        raise ValueError("Muse vision patch capacity must be a multiple of 256 from 1024 to 4096, e.g. 4096")
    return cap


@dataclass(frozen=True)
class MuseConfig(TextLLMExporterConfig):
    dflash2: str | None = None
    sliding_window: int = 2048
    vision_layers: int = 50
    image_size: int = 448
    vision_patch_capacity: int | None = None


MODELS = {
    "muse_glimmer_1_5_30b": MuseConfig(
        model_dir="meta-models/Muse-Glimmer-1.5-30B",
        context_length=DEFAULT_CONTEXT,
        input_sequence_lengths=(256, 1),
        llm_layers=52,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
