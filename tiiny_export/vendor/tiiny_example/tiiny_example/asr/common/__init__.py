"""Shared audio, embedding, and CLI utilities for ASR demos."""

from .audio import (
    apply_lfr,
    extract_fbank_features,
    extract_funasr_features,
    extract_whisper_features,
    load_wav,
    resample_audio,
)
from .demo import parse_args, print_result


__all__ = [
    "apply_lfr",
    "extract_fbank_features",
    "extract_funasr_features",
    "extract_whisper_features",
    "load_wav",
    "parse_args",
    "print_result",
    "resample_audio",
]
