"""Shared CLI argument parser and output helpers for TTS demos."""

from __future__ import annotations

import argparse
from pathlib import Path

from tiiny_example.common.logging import get_logger

from .audio import save_wav


def parse_args(
    description: str | None,
    *,
    voice: bool = False,
    ref_audio: bool = False,
    ref_text: bool = False,
    instruct: bool = False,
    language: bool = False,
    steps: bool = False,
    guidance_scale: bool = False,
    max_tokens: bool = False,
    default_output: str = "output/audio.wav",
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", required=True, help="Exported TTS package directory")
    parser.add_argument("--text", required=True, help="Text to synthesize")
    parser.add_argument("--output", default=default_output, help="Output WAV path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level",
    )
    if voice:
        parser.add_argument("--voice", default=None, help="Speaker or voice name")
    if ref_audio:
        parser.add_argument("--ref-audio", default=None, help="Reference WAV path for voice cloning")
    if ref_text:
        parser.add_argument("--ref-text", default="", help="Transcript of the reference audio")
    if instruct:
        parser.add_argument("--instruct", default="", help="Optional style or voice design instruction")
    if language:
        parser.add_argument("--language", default="auto", help="Target language name (e.g. auto, english, chinese)")
    if steps:
        parser.add_argument("--steps", type=int, default=None, help="Diffusion or flow-matching steps")
    if guidance_scale:
        parser.add_argument("--guidance-scale", type=float, default=None, help="Classifier-free guidance scale")
    if max_tokens:
        parser.add_argument("--max-tokens", type=int, default=None, help="Maximum speech frames/tokens to generate")
    return parser.parse_args()


def save_audio(waveform, sample_rate: int, output: str | Path, elapsed: float, logger=None) -> Path:
    path = save_wav(waveform, output, sample_rate)
    num_samples = int(waveform.numel()) if hasattr(waveform, "numel") else int(len(waveform))
    duration = num_samples / float(sample_rate) if sample_rate > 0 else 0.0
    rtf = elapsed / duration if duration > 0 else 0.0
    log = logger if logger is not None else get_logger(__name__)
    log.info(
        "Saved %.2fs audio (%d Hz) to %s in %.2fs (RTF %.2f)",
        duration,
        sample_rate,
        path,
        elapsed,
        rtf,
    )
    print(path)
    return path
