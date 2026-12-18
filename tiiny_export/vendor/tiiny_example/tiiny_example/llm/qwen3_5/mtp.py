"""Shifted-pair MTP speculative decoding for Qwen3.5 hybrid-attention graphs."""

from __future__ import annotations

import math
import time
from collections.abc import Collection, Sequence
from typing import Any

import torch
import torch.nn.functional as F

from tiiny_example.common.runtime.craft import CraftSession
from tiiny_example.common.sampler import Sampler
from tiiny_example.llm.common.generation import GenerationConfig
from tiiny_example.llm.qwen3_5.state import HybridStatePool


def _apply_penalties(
    logits: torch.Tensor,
    seen_counts: dict[int, int],
    repetition_penalty: float,
    presence_penalty: float,
    frequency_penalty: float,
) -> torch.Tensor:
    scores = logits.reshape(-1).float().clone()
    if not seen_counts:
        return scores
    vocab = int(scores.numel())
    ids = [tok for tok in seen_counts if 0 <= tok < vocab]
    if not ids:
        return scores
    idx = torch.tensor(ids, dtype=torch.long)
    vals = scores[idx]
    if repetition_penalty != 1.0:
        vals = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
    if presence_penalty != 0.0:
        vals = vals - presence_penalty
    if frequency_penalty != 0.0:
        counts = torch.tensor([seen_counts[tok] for tok in ids], dtype=torch.float32)
        vals = vals - frequency_penalty * counts
    scores[idx] = vals
    return scores


def _warped_probs(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    seen_counts: dict[int, int] | None = None,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
) -> torch.Tensor:
    scores = (
        _apply_penalties(logits, seen_counts, repetition_penalty, presence_penalty, frequency_penalty)
        if seen_counts is not None
        else logits.reshape(-1).float()
    )
    vocab = int(scores.numel())

    if top_k > 0 and top_k < vocab:
        top_vals, top_idx = torch.topk(scores, top_k, sorted=True)
        scaled = top_vals / temperature
        if min_p > 0.0:
            min_thresh = scaled[0] + math.log(min_p)
            keep_mask = scaled >= min_thresh
            keep_mask[0] = True
            scaled = torch.where(keep_mask, scaled, torch.full_like(scaled, float("-inf")))
        sub_probs = torch.softmax(scaled, dim=-1)
        if top_p < 1.0:
            cum_probs = torch.cumsum(sub_probs, dim=-1)
            remove = (cum_probs - sub_probs) >= top_p
            remove[0] = False
            sub_probs = torch.where(remove, torch.zeros_like(sub_probs), sub_probs)
            total = sub_probs.sum()
            sub_probs = sub_probs / total if total > 0 else torch.eye(1, top_k, dtype=sub_probs.dtype)[0]
        probs = torch.zeros(vocab, dtype=torch.float32)
        probs.scatter_(0, top_idx, sub_probs)
        return probs

    scaled = scores / temperature
    if min_p > 0.0:
        max_val = scaled.max()
        min_thresh = max_val + math.log(min_p)
        keep_mask = scaled >= min_thresh
        if not keep_mask.any():
            keep_mask[int(scaled.argmax().item())] = True
        scaled = torch.where(keep_mask, scaled, torch.full_like(scaled, float("-inf")))

    probs = torch.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_sorted = (cum_probs - sorted_probs) >= top_p
        remove_sorted[0] = False
        sorted_probs = torch.where(remove_sorted, torch.zeros_like(sorted_probs), sorted_probs)
        probs = torch.zeros_like(probs)
        probs.scatter_(0, sorted_idx, sorted_probs)
        total = probs.sum()
        if total > 0:
            probs = probs / total
        else:
            probs[int(sorted_idx[0].item())] = 1.0
    return probs


class _SpeculativeSampler:
    """Greedy and Leviathan rejection sampling aligned with GenerationConfig."""

    def __init__(self, generation: GenerationConfig, prompt_ids: torch.Tensor | None) -> None:
        self.temperature = float(generation.temperature)
        self.top_k = int(generation.top_k)
        self.top_p = float(generation.top_p)
        self.min_p = float(generation.min_p)
        self.repetition_penalty = float(generation.repetition_penalty)
        self.presence_penalty = float(generation.presence_penalty)
        self.frequency_penalty = float(generation.frequency_penalty)
        self.has_penalties = (
            self.repetition_penalty != 1.0 or self.presence_penalty != 0.0 or self.frequency_penalty != 0.0
        )
        self.is_greedy = self.temperature == 0.0
        self.seen_counts: dict[int, int] = {}
        if self.has_penalties and prompt_ids is not None:
            for tok in prompt_ids.reshape(-1).tolist():
                tok_int = int(tok)
                self.seen_counts[tok_int] = self.seen_counts.get(tok_int, 0) + 1
        self._rng: torch.Generator | None = None
        if not self.is_greedy:
            self._rng = torch.Generator(device="cpu")
            if generation.seed is not None:
                self._rng.manual_seed(int(generation.seed) & 0xFFFFFFFFFFFFFFFF)
            else:
                self._rng.seed()

    def record(self, token_id: int) -> None:
        if self.has_penalties:
            self.seen_counts[token_id] = self.seen_counts.get(token_id, 0) + 1

    def _counts_with(self, extra_tokens: Sequence[int]) -> dict[int, int] | None:
        if not self.has_penalties:
            return None
        if not extra_tokens:
            return self.seen_counts
        counts = dict(self.seen_counts)
        for tok in extra_tokens:
            counts[tok] = counts.get(tok, 0) + 1
        return counts

    def sample_draft(self, logits: torch.Tensor, prefix_candidates: Sequence[int]) -> tuple[int, torch.Tensor | None]:
        scores = logits.reshape(-1, logits.shape[-1])[-1]
        if self.is_greedy:
            if not self.has_penalties:
                return int(scores.argmax().item()), None
            penalized = _apply_penalties(
                scores,
                self._counts_with(prefix_candidates) or {},
                self.repetition_penalty,
                self.presence_penalty,
                self.frequency_penalty,
            )
            return int(penalized.argmax().item()), None

        probs = _warped_probs(
            scores,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            min_p=self.min_p,
            seen_counts=self._counts_with(prefix_candidates),
            repetition_penalty=self.repetition_penalty,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
        )
        token = int(torch.multinomial(probs, 1, generator=self._rng).item())
        return token, probs

    def sample_single(self, logits: torch.Tensor) -> int:
        token, _ = self.sample_draft(logits, ())
        return token

    def verify(
        self,
        verify_logits: torch.Tensor,
        candidates: Sequence[int],
        draft_probs: Sequence[torch.Tensor],
    ) -> tuple[int, int]:
        logits_2d = verify_logits.reshape(-1, verify_logits.shape[-1])
        n = len(candidates)
        if self.is_greedy:
            for j in range(n):
                scores = (
                    _apply_penalties(
                        logits_2d[j],
                        self._counts_with(candidates[:j]) or {},
                        self.repetition_penalty,
                        self.presence_penalty,
                        self.frequency_penalty,
                    )
                    if self.has_penalties
                    else logits_2d[j]
                )
                target_tok = int(scores.argmax().item())
                if target_tok != candidates[j]:
                    return j, target_tok
            bonus_scores = (
                _apply_penalties(
                    logits_2d[n],
                    self._counts_with(candidates) or {},
                    self.repetition_penalty,
                    self.presence_penalty,
                    self.frequency_penalty,
                )
                if self.has_penalties
                else logits_2d[n]
            )
            return n, int(bonus_scores.argmax().item())

        for j in range(n):
            p_j = _warped_probs(
                logits_2d[j],
                temperature=self.temperature,
                top_k=self.top_k,
                top_p=self.top_p,
                min_p=self.min_p,
                seen_counts=self._counts_with(candidates[:j]),
                repetition_penalty=self.repetition_penalty,
                presence_penalty=self.presence_penalty,
                frequency_penalty=self.frequency_penalty,
            )
            q_j = draft_probs[j]
            cand = candidates[j]
            p_c = float(p_j[cand].item())
            q_c = float(q_j[cand].item())
            accept_prob = 1.0 if p_c >= q_c else (p_c / q_c if q_c > 0.0 else 0.0)
            u = float(torch.rand((), generator=self._rng).item())
            if u >= accept_prob:
                residual = torch.clamp(p_j - q_j, min=0.0)
                residual_sum = float(residual.sum().item())
                if residual_sum > 0.0:
                    next_tok = int(torch.multinomial(residual / residual_sum, 1, generator=self._rng).item())
                else:
                    next_tok = int(torch.multinomial(p_j, 1, generator=self._rng).item())
                return j, next_tok

        p_n = _warped_probs(
            logits_2d[n],
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            min_p=self.min_p,
            seen_counts=self._counts_with(candidates),
            repetition_penalty=self.repetition_penalty,
            presence_penalty=self.presence_penalty,
            frequency_penalty=self.frequency_penalty,
        )
        return n, int(torch.multinomial(p_n, 1, generator=self._rng).item())


@torch.inference_mode()
def generate_mtp_tokens(
    *,
    prefill: CraftSession,
    verify: CraftSession,
    decode: CraftSession,
    mtp_prefill: CraftSession,
    mtp_catchup: CraftSession,
    mtp_decode: CraftSession,
    state_pool: HybridStatePool,
    embedding_weight: torch.Tensor,
    embeddings: torch.Tensor,
    position_ids: torch.Tensor,
    next_position: int,
    prompt_ids: torch.Tensor | None,
    input_length: int,
    context_length: int,
    prefill_length: int,
    mtp_prefill_length: int,
    num_draft_tokens: int,
    verify_length: int,
    limit: int,
    generation: GenerationConfig,
    sampler: Sampler | None,
    eos_ids: Collection[int],
    tokenizer: Any,
    total_start: float,
) -> tuple[str, dict[str, Any]]:
    """Run chunked target+MTP prefill followed by shifted-pair speculative decoding."""
    token_offsets = torch.arange(prefill_length)[None, :]
    verify_offsets = torch.arange(verify_length)[None, :]
    mtp_catchup_length = int(mtp_catchup.input_shape("target_hidden")[1])

    prefill_start = time.perf_counter()
    logits: torch.Tensor | None = None
    prev_chunk_last_h: torch.Tensor | None = None
    past_mtp = 0

    for past_length in range(0, input_length, prefill_length):
        chunk = embeddings[:, past_length : past_length + prefill_length]
        current_length = int(chunk.shape[1])
        pad = prefill_length - current_length
        positions = F.pad(position_ids[:, :, past_length : past_length + current_length], (0, pad))
        inputs = {
            "hidden": F.pad(chunk, (0, 0, 0, pad)),
            "time_position_ids": positions[0, 0],
            "height_position_ids": positions[1, 0],
            "width_position_ids": positions[2, 0],
            "valid": torch.tensor([past_length], dtype=torch.int32),
            "current": torch.tensor([current_length], dtype=torch.int32),
            "linear_mask": (token_offsets < current_length).half(),
        }
        prefill_out = prefill.run_named(inputs, outputs=("logits", "hidden_states"))
        logits = prefill_out["logits"]
        h_chunk = prefill_out["hidden_states"][:, :current_length]

        # Build shifted pairs (H[i], emb[i + 1]) at pos[i + 1], carrying H[-1] across chunks.
        pair_h: torch.Tensor | None = None
        pair_emb: torch.Tensor | None = None
        pair_pos: torch.Tensor | None = None
        if prev_chunk_last_h is None:
            if current_length > 1:
                pair_h = h_chunk[:, :-1]
                pair_emb = embeddings[:, 1:current_length]
                pair_pos = position_ids[:, :, 1:current_length]
        else:
            pair_h = torch.cat([prev_chunk_last_h, h_chunk[:, :-1]], dim=1)
            pair_emb = embeddings[:, past_length : past_length + current_length]
            pair_pos = position_ids[:, :, past_length : past_length + current_length]
        prev_chunk_last_h = h_chunk[:, -1:].clone()

        if pair_h is not None and pair_emb is not None and pair_pos is not None:
            num_pairs = int(pair_h.shape[1])
            for offset in range(0, num_pairs, mtp_prefill_length):
                sub_emb = pair_emb[:, offset : offset + mtp_prefill_length]
                sub_h = pair_h[:, offset : offset + mtp_prefill_length]
                sub_len = int(sub_h.shape[1])
                sub_pad = mtp_prefill_length - sub_len
                sub_pos = F.pad(pair_pos[:, :, offset : offset + sub_len], (0, sub_pad))
                mtp_inputs = {
                    "next_token_embedding": F.pad(sub_emb, (0, 0, 0, sub_pad)),
                    "target_hidden": F.pad(sub_h, (0, 0, 0, sub_pad)),
                    "time_position_ids": sub_pos[0, 0],
                    "height_position_ids": sub_pos[1, 0],
                    "width_position_ids": sub_pos[2, 0],
                    "valid": torch.tensor([past_mtp], dtype=torch.int32),
                    "current": torch.tensor([sub_len], dtype=torch.int32),
                }
                mtp_prefill.run_named(mtp_inputs, outputs=())
                past_mtp += sub_len

    prefill_seconds = time.perf_counter() - prefill_start
    assert logits is not None and prev_chunk_last_h is not None

    past_target = input_length
    last_target_h = prev_chunk_last_h
    spec_sampler = _SpeculativeSampler(generation, prompt_ids)

    first_scores = logits.reshape(-1, logits.shape[-1])[-1]
    pending = int((first_scores.argmax() if sampler is None else sampler(first_scores, prompt_ids)).item())

    generated: list[int] = []
    verify_steps = 0
    fallback_decode_steps = 0
    draft_tokens_total = 0
    accepted_drafts_total = 0
    decode_seconds = 0.0

    if pending not in eos_ids:
        generated.append(pending)
        spec_sampler.record(pending)

        if limit > 1:
            decode_start = time.perf_counter()
            stopped = False

            while len(generated) < limit and not stopped:
                remaining = limit - len(generated)
                if remaining == 1 or past_target + verify_length > context_length:
                    past_before = past_target
                    pos_val = next_position + past_before - input_length
                    pos_t = torch.tensor([pos_val], dtype=torch.int32)
                    pending_emb = F.embedding(torch.tensor([[pending]], dtype=torch.long), embedding_weight)
                    decode_inputs = {
                        "hidden": pending_emb,
                        "time_position_ids": pos_t,
                        "height_position_ids": pos_t,
                        "width_position_ids": pos_t,
                        "valid": torch.tensor([past_before], dtype=torch.int32),
                        "current": torch.tensor([1], dtype=torch.int32),
                        "linear_mask": torch.ones((1, 1), dtype=torch.float16),
                    }
                    decode_out = decode.run_named(decode_inputs, outputs=("logits", "hidden_states"))
                    state_pool.sync_from_decode()
                    fallback_decode_steps += 1
                    past_target += 1

                    next_tok = spec_sampler.sample_single(decode_out["logits"])
                    if next_tok in eos_ids:
                        stopped = True
                        break
                    generated.append(next_tok)
                    spec_sampler.record(next_tok)

                    if len(generated) < limit:
                        mtp_step_inputs = {
                            "next_token_embedding": pending_emb,
                            "target_hidden": last_target_h,
                            "time_position_ids": pos_t,
                            "height_position_ids": pos_t,
                            "width_position_ids": pos_t,
                            "valid": torch.tensor([past_mtp], dtype=torch.int32),
                            "current": torch.tensor([1], dtype=torch.int32),
                        }
                        mtp_decode.run_named(mtp_step_inputs, outputs=())
                        past_mtp += 1
                        last_target_h = decode_out["hidden_states"].clone()
                        pending = next_tok
                    continue

                # Speculative draft: j=0 commits exact (embed(pending), last_target_h) into MTP slot past_target - 1.
                candidate_count = min(num_draft_tokens, remaining - 1)
                cand_in = pending
                draft_h = last_target_h
                candidates: list[int] = []
                draft_probs: list[torch.Tensor] = []

                for j in range(candidate_count):
                    pos_val = next_position + (past_target - input_length) + j
                    pos_t = torch.tensor([pos_val], dtype=torch.int32)
                    mtp_inputs = {
                        "next_token_embedding": F.embedding(
                            torch.tensor([[cand_in]], dtype=torch.long), embedding_weight
                        ),
                        "target_hidden": draft_h,
                        "time_position_ids": pos_t,
                        "height_position_ids": pos_t,
                        "width_position_ids": pos_t,
                        "valid": torch.tensor([past_target - 1 + j], dtype=torch.int32),
                        "current": torch.tensor([1], dtype=torch.int32),
                    }
                    mtp_out = mtp_decode.run_named(mtp_inputs, outputs=("logits", "mtp_hidden_states"))
                    cand, cand_prob = spec_sampler.sample_draft(mtp_out["logits"], candidates)
                    candidates.append(cand)
                    if cand_prob is not None:
                        draft_probs.append(cand_prob)
                    draft_h = mtp_out["mtp_hidden_states"]
                    cand_in = cand
                    if cand in eos_ids:
                        break

                verify_tokens = [pending, *candidates]
                n_cur = len(verify_tokens)
                pad = verify_length - n_cur
                verify_emb = F.embedding(torch.tensor([verify_tokens], dtype=torch.long), embedding_weight)
                base_pos = next_position + (past_target - input_length)
                pos_padded = F.pad(torch.arange(base_pos, base_pos + n_cur, dtype=torch.int32), (0, pad))
                verify_inputs = {
                    "hidden": F.pad(verify_emb, (0, 0, 0, pad)),
                    "time_position_ids": pos_padded,
                    "height_position_ids": pos_padded,
                    "width_position_ids": pos_padded,
                    "valid": torch.tensor([past_target], dtype=torch.int32),
                    "current": torch.tensor([n_cur], dtype=torch.int32),
                    "linear_mask": (verify_offsets < n_cur).half(),
                }
                verify_out = verify.run_named(verify_inputs, outputs=("logits", "hidden_states"))
                verify_logits = verify_out["logits"]
                verify_hidden = verify_out["hidden_states"]

                accepted, next_pending = spec_sampler.verify(verify_logits, candidates, draft_probs)
                state_pool.commit_verify(accepted)

                verify_steps += 1
                draft_tokens_total += len(candidates)
                accepted_drafts_total += accepted

                past_before = past_target
                past_target = past_before + accepted + 1
                last_target_h = verify_hidden[:, accepted : accepted + 1].clone()
                # MTP slot past_before - 1 already holds exact (embed(pending), prev_last_target_h) from j=0.
                past_mtp = past_before

                for tok in candidates[:accepted]:
                    if tok in eos_ids:
                        stopped = True
                        break
                    generated.append(tok)
                    spec_sampler.record(tok)
                    if len(generated) >= limit:
                        stopped = True
                        break

                if not stopped:
                    if next_pending in eos_ids:
                        stopped = True
                    else:
                        generated.append(next_pending)
                        spec_sampler.record(next_pending)
                        if len(generated) >= limit:
                            stopped = True

                if not stopped and accepted > 0:
                    if past_before + mtp_catchup_length <= context_length:
                        catchup_pad = mtp_catchup_length - accepted
                        catchup_emb = F.embedding(
                            torch.tensor([candidates[:accepted]], dtype=torch.long), embedding_weight
                        )
                        catchup_h = verify_hidden[:, :accepted]
                        catchup_pos = F.pad(
                            torch.arange(base_pos + 1, base_pos + 1 + accepted, dtype=torch.int32),
                            (0, catchup_pad),
                        )
                        catchup_inputs = {
                            "next_token_embedding": F.pad(catchup_emb, (0, 0, 0, catchup_pad)),
                            "target_hidden": F.pad(catchup_h, (0, 0, 0, catchup_pad)),
                            "time_position_ids": catchup_pos,
                            "height_position_ids": catchup_pos,
                            "width_position_ids": catchup_pos,
                            "valid": torch.tensor([past_before], dtype=torch.int32),
                            "current": torch.tensor([accepted], dtype=torch.int32),
                        }
                        mtp_catchup.run_named(catchup_inputs, outputs=())
                    else:
                        for j in range(accepted):
                            pos_t = torch.tensor([base_pos + 1 + j], dtype=torch.int32)
                            catchup_step = {
                                "next_token_embedding": F.embedding(
                                    torch.tensor([[candidates[j]]], dtype=torch.long), embedding_weight
                                ),
                                "target_hidden": verify_hidden[:, j : j + 1],
                                "time_position_ids": pos_t,
                                "height_position_ids": pos_t,
                                "width_position_ids": pos_t,
                                "valid": torch.tensor([past_before + j], dtype=torch.int32),
                                "current": torch.tensor([1], dtype=torch.int32),
                            }
                            mtp_decode.run_named(catchup_step, outputs=())
                    past_mtp = past_before + accepted

                pending = next_pending

            decode_steps = verify_steps + fallback_decode_steps
            decode_seconds = time.perf_counter() - decode_start if decode_steps else 0.0
        else:
            decode_steps = 0
    else:
        decode_steps = 0

    generated_in_decode = max(len(generated) - 1, 0)
    stats: dict[str, Any] = {
        "prompt_tokens": input_length,
        "generated_tokens": len(generated),
        "decode_steps": decode_steps,
        "verify_steps": verify_steps,
        "draft_tokens_total": draft_tokens_total,
        "accepted_drafts_total": accepted_drafts_total,
        "avg_accepted_per_round": accepted_drafts_total / verify_steps if verify_steps > 0 else 0.0,
        "acceptance_rate": accepted_drafts_total / draft_tokens_total if draft_tokens_total > 0 else 0.0,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "prefill_tps": input_length / prefill_seconds if prefill_seconds > 0 else 0.0,
        "decode_tps": generated_in_decode / decode_seconds if decode_seconds > 0 else 0.0,
        "total_seconds": time.perf_counter() - total_start,
    }
    return tokenizer.decode(generated, skip_special_tokens=True), stats
