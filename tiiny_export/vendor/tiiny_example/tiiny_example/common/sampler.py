"""Fast native CPU token sampler backed by the compiled C++17 extension."""

from __future__ import annotations

import secrets

import torch

from tiiny_example.common import _sampler


class Sampler:
    """Token sampler supporting greedy, temperature, top-k, top-p, min-p, penalties, and reproducible seeds."""

    def __init__(
        self,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        *,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        seed: int | None = None,
    ) -> None:
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not 0 <= min_p <= 1:
            raise ValueError("min_p must be in [0, 1]")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")

        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.min_p = float(min_p)
        self.repetition_penalty = float(repetition_penalty)
        self.presence_penalty = float(presence_penalty)
        self.frequency_penalty = float(frequency_penalty)
        self.seed = seed

        self.generated_ids: list[int] = []
        self._seen_counts: dict[int, int] = {}
        self._prompt_loaded = False
        self._seen_dirty = False
        self._seen_ids_buf: torch.Tensor | None = None
        self._seen_counts_buf: torch.Tensor | None = None

        self._has_penalties = (
            self.repetition_penalty != 1.0 or self.presence_penalty != 0.0 or self.frequency_penalty != 0.0
        )
        # Preserve legacy convention: (temperature=1.0, top_k=0, top_p=1.0, min_p=0.0) acts as greedy.
        self._is_greedy = self.temperature == 0.0 or (
            self.temperature == 1.0 and self.top_k == 0 and self.top_p >= 1.0 and self.min_p == 0.0
        )
        self._ctx = _sampler.create(self._initial_seed())

    def _initial_seed(self) -> int:
        if self.seed is not None:
            return int(self.seed) & 0xFFFFFFFFFFFFFFFF
        return secrets.randbits(64)

    def reset(self) -> None:
        """Clear generated history and restore the initial RNG seed if one was configured."""
        self.generated_ids.clear()
        self._seen_counts.clear()
        self._prompt_loaded = False
        self._seen_dirty = False
        self._seen_ids_buf = None
        self._seen_counts_buf = None
        if self.seed is not None:
            _sampler.reseed(self._ctx, self._initial_seed())

    def _update_prompt_seen(self, input_ids: torch.Tensor | None) -> None:
        if not self._has_penalties or self._prompt_loaded or input_ids is None:
            return
        for tok in input_ids.reshape(-1).tolist():
            tok_int = int(tok)
            self._seen_counts[tok_int] = self._seen_counts.get(tok_int, 0) + 1
        self._prompt_loaded = True
        self._seen_dirty = True

    def _record_generated(self, token_id: int) -> None:
        self.generated_ids.append(token_id)
        if self._has_penalties:
            self._seen_counts[token_id] = self._seen_counts.get(token_id, 0) + 1
            self._seen_dirty = True

    def _refresh_seen_buffers(self) -> tuple[int, int, int]:
        if not self._seen_counts:
            return 0, 0, 0
        if self._seen_dirty or self._seen_ids_buf is None:
            ids = list(self._seen_counts.keys())
            self._seen_ids_buf = torch.tensor(ids, dtype=torch.int32)
            if self.frequency_penalty != 0.0:
                counts = [self._seen_counts[i] for i in ids]
                self._seen_counts_buf = torch.tensor(counts, dtype=torch.int32)
            else:
                self._seen_counts_buf = None
            self._seen_dirty = False
        ids_ptr = self._seen_ids_buf.data_ptr()
        counts_ptr = self._seen_counts_buf.data_ptr() if self._seen_counts_buf is not None else 0
        return ids_ptr, counts_ptr, int(self._seen_ids_buf.numel())

    @torch.inference_mode()
    def __call__(self, logits: torch.Tensor, input_ids: torch.Tensor | None = None) -> torch.Tensor:
        scores = logits.reshape(-1, logits.shape[-1])[-1]
        if scores.device.type != "cpu":
            scores = scores.cpu()
        if scores.dtype not in (torch.float16, torch.float32):
            scores = scores.float()
        if not scores.is_contiguous():
            scores = scores.contiguous()

        self._update_prompt_seen(input_ids)
        is_fp16 = 1 if scores.dtype == torch.float16 else 0
        ids_ptr, counts_ptr, num_seen = self._refresh_seen_buffers() if self._has_penalties else (0, 0, 0)
        temp = 0.0 if self._is_greedy else self.temperature

        token_id = _sampler.sample(
            self._ctx,
            scores.data_ptr(),
            int(scores.numel()),
            is_fp16,
            ids_ptr,
            counts_ptr,
            num_seen,
            temp,
            self.top_k,
            self.top_p,
            self.min_p,
            self.repetition_penalty,
            self.presence_penalty,
            self.frequency_penalty,
        )
        self._record_generated(token_id)
        return torch.tensor([token_id], dtype=torch.long, device=logits.device)
