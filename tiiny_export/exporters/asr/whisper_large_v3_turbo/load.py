"""Load Whisper-large-v3-turbo modules from a HuggingFace checkpoint.

The exporter targets the upstream ``transformers`` Whisper implementation
directly, so no ``native/`` copy is vendored.  ``attn_implementation`` is forced
to ``eager`` because every exported module is traced through the wrapper
replacements, and the HF parity reference must match the original eager math.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration


def load_model_config(model_dir: str | Path) -> WhisperConfig:
    """Read ``config.json`` only; used to size graphs without loading weights."""
    return WhisperConfig.from_pretrained(Path(model_dir).expanduser().resolve(), local_files_only=True)


def load_whisper_model(
    model_dir: str | Path,
    *,
    device_map: str = "cpu",
    torch_dtype: torch.dtype = torch.float16,
) -> WhisperForConditionalGeneration:
    root = Path(model_dir).expanduser().resolve()
    return WhisperForConditionalGeneration.from_pretrained(
        root,
        dtype=torch_dtype,
        device_map=device_map,
        local_files_only=True,
        attn_implementation="eager",
    ).eval()


def load_whisper_encoder(model_dir: str | Path, **kwargs: Any):
    return load_whisper_model(model_dir, **kwargs).model.encoder


def load_whisper_decoder(model_dir: str | Path, **kwargs: Any):
    return load_whisper_model(model_dir, **kwargs).model.decoder


def load_generation_config(model_dir: str | Path) -> dict[str, Any]:
    """Read the decoding constants that the runtime must apply verbatim."""
    return json.loads((Path(model_dir).expanduser().resolve() / "generation_config.json").read_text(encoding="utf-8"))


__all__ = [
    "load_generation_config",
    "load_model_config",
    "load_whisper_decoder",
    "load_whisper_encoder",
    "load_whisper_model",
]
