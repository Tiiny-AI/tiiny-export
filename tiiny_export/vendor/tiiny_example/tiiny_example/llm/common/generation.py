"""Single-request decoding shared by chunked text and multimodal models."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any

import torch

from tiiny_example.common.sampler import Sampler


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if self.top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")

    def token_limit(self, prompt_length: int, context_length: int) -> int:
        if not 0 < prompt_length < context_length:
            raise ValueError(f"Prompt must contain 1 to {context_length - 1} tokens")
        return min(self.max_new_tokens, context_length - prompt_length)

    def make_sampler(self) -> Sampler:
        return Sampler(
            self.temperature,
            self.top_k,
            self.top_p,
            self.repetition_penalty,
            min_p=self.min_p,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
            seed=self.seed,
        )


def generate_tokens(
    logits: torch.Tensor,
    decode_step: Callable[[int, int], torch.Tensor],
    *,
    prompt_ids: torch.Tensor | None,
    input_length: int,
    limit: int,
    sampler: Sampler | None,
    eos_ids: Collection[int],
    tokenizer: Any,
    prefill_seconds: float,
    total_start: float,
) -> tuple[str, dict[str, int | float]]:
    generated = []
    decode_steps = 0
    start = time.perf_counter()
    for step in range(limit):
        scores = logits.reshape(-1, logits.shape[-1])[-1]
        token = int((scores.argmax() if sampler is None else sampler(scores, prompt_ids)).item())
        if token in eos_ids:
            break
        generated.append(token)
        if step + 1 == limit:
            break
        logits = decode_step(token, input_length + step)
        decode_steps += 1
    # The first token comes from prefill and does not execute the decode graph.
    decode_seconds = time.perf_counter() - start if decode_steps else 0.0
    stats = {
        "prompt_tokens": input_length,
        "generated_tokens": len(generated),
        "decode_steps": decode_steps,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "prefill_tps": input_length / prefill_seconds if prefill_seconds > 0 else 0.0,
        "decode_tps": decode_steps / decode_seconds if decode_seconds > 0 else 0.0,
        "total_seconds": time.perf_counter() - total_start,
    }
    return tokenizer.decode(generated, skip_special_tokens=True), stats
