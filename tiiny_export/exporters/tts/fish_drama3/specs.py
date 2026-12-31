"""Fish Audio Drama 3 package profile and fixed XH2 buckets."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


# Backbone and Codebook-MTP
MAX_CONTEXT = 10240
INPUT_SEQUENCE_LENGTHS = (256, 1)

# Runtime assets
TOKEN_EMBEDDING = "token_embedding.safetensors"
CODEBOOK_EMBEDDING = "codebook_embeddings.safetensors"
TOKENIZER = "tokenizer/tokenizer.json"

# Audio and codebooks
SAMPLE_RATE = 44100
NUM_CODEBOOKS = 10
SEMANTIC_CODEBOOK_SIZE = 4096
RESIDUAL_CODEBOOK_SIZE = 1024

# Codec architecture
CODEC_LAYERS = 8
CODEC_HEADS = 16
CODEC_HEAD_DIM = 64
CODEC_DIM = CODEC_HEADS * CODEC_HEAD_DIM
CODEC_HOP_LENGTH = 2048
CONVNEXT_HISTORY = 6

# Codec streaming
CODEC_CHUNK_SIZE = 8
CODEC_ENCODER_CHUNK_SIZE = 64
CODEC_WINDOW = 128
CODEC_MAX_POSITIONS = 32768

# DAC encoder
DAC_ENCODER_LAYERS = 4
DAC_FRAMES_PER_CODE = 4
DAC_ENCODER_WINDOW = CODEC_WINDOW * DAC_FRAMES_PER_CODE
CODEC_ENCODER_MAX_POSITIONS = CODEC_MAX_POSITIONS // DAC_FRAMES_PER_CODE


def _cache_capacity(window: int, chunk_size: int) -> int:
    """Align the previous window minus one and the full current chunk to 16 positions."""
    length = window - 1 + chunk_size
    return (length + 15) // 16 * 16


CODEC_CACHE_CAPACITY = _cache_capacity(CODEC_WINDOW, CODEC_CHUNK_SIZE)
QUANTIZER_CACHE_CAPACITY = _cache_capacity(CODEC_WINDOW, CODEC_ENCODER_CHUNK_SIZE)
DAC_ENCODER_CACHE_CAPACITY = _cache_capacity(DAC_ENCODER_WINDOW, CODEC_ENCODER_CHUNK_SIZE * DAC_FRAMES_PER_CODE)

# Export components
MTP_COMPONENTS = tuple(f"mtp_{index}" for index in range(1, NUM_CODEBOOKS))
CODEC_COMPONENTS = ("codec_encoder", "codec_decoder")


def parse_context(value: str | int) -> int:
    match = re.fullmatch(r"([0-9]+)([kK]?)", str(value).strip())
    if match:
        length = int(match[1]) * (1024 if match[2] else 1)
        if 0 < length <= MAX_CONTEXT and length % INPUT_SEQUENCE_LENGTHS[0] == 0:
            return length
    raise ValueError(f"Drama 3 context must be a positive multiple of {INPUT_SEQUENCE_LENGTHS[0]} up to {MAX_CONTEXT}")


def resolve_codec_path(root: Path) -> Path:
    local = root / "codec.pth"
    sibling = root.parent / "s2-pro" / "codec.pth"
    return sibling if not local.is_file() and sibling.is_file() else local


@dataclass(frozen=True)
class FishDrama3Config:
    model_dir: str = "fishaudio/drama-3"
    context_length: int = MAX_CONTEXT

    @property
    def buckets(self) -> dict[str, tuple[int, ...]]:
        return {
            "llm": INPUT_SEQUENCE_LENGTHS,
            **{name: INPUT_SEQUENCE_LENGTHS for name in MTP_COMPONENTS},
            "codec_encoder": (CODEC_ENCODER_CHUNK_SIZE,),
            "codec_decoder": (CODEC_CHUNK_SIZE,),
        }


MODELS = {"fish_drama3": FishDrama3Config()}
