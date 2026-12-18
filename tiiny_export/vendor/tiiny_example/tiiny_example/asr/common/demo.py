"""Shared CLI argument parser and output helpers for ASR demos."""

from __future__ import annotations

import argparse

from tiiny_example.common.logging import get_logger


def parse_args(
    description: str | None,
    *,
    language: bool = False,
    prompt: bool = False,
    task: bool = False,
    timestamps: bool = False,
    default_max_tokens: int = 512,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model-dir", required=True, help="Exported ASR package directory")
    parser.add_argument("--audio", required=True, help="Input WAV audio path")
    parser.add_argument("--max-tokens", type=int, default=default_max_tokens, help="Maximum tokens to decode")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling cutoff")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p nucleus cutoff")
    parser.add_argument("--seed", type=int, default=42, help="Random seed when sampling")
    parser.add_argument(
        "--log-level",
        default="INFO",
        type=str.upper,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level",
    )
    if language:
        parser.add_argument("--language", default="", help="Optional language hint or code")
    if prompt:
        parser.add_argument("--prompt", default="", help="Optional user prompt override")
    if task:
        parser.add_argument(
            "--task",
            default="transcribe",
            choices=["transcribe", "translate"],
            help="ASR task mode",
        )
    if timestamps:
        parser.add_argument("--timestamps", action="store_true", help="Include timestamp tokens/segments")
    return parser.parse_args()


def print_result(text: str, elapsed: float, *, audio_seconds: float | None = None, logger=None) -> None:
    log = logger if logger is not None else get_logger(__name__)
    if audio_seconds and audio_seconds > 0:
        log.info("Transcribed %.2fs audio in %.2fs (RTF %.2f)", audio_seconds, elapsed, elapsed / audio_seconds)
    else:
        log.info("Transcribed in %.2fs", elapsed)
    print(text)
