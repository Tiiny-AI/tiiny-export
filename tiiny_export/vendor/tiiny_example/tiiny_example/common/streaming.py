from __future__ import annotations

import logging
from typing import List, Tuple, Union

import numpy as np
import torch


def to_token_int(token_id: Union[int, np.integer, torch.Tensor]) -> int:
    """Convert token id from scalar tensor/ndarray/python int to python int."""
    if isinstance(token_id, torch.Tensor):
        return int(token_id.item())
    if isinstance(token_id, np.integer):
        return int(token_id)
    return int(token_id)


def decode_stream_delta(
    processor,
    decode_token_ids: List[int],
    emitted_text: str,
    skip_special_token: bool = True,
) -> Tuple[str, str]:
    """Decode accumulated token ids and return only incremental text."""
    decoded = processor.decode(decode_token_ids, skip_special_token=skip_special_token)
    decoded_text = decoded[0] if isinstance(decoded, (list, tuple)) else decoded
    if decoded_text.startswith(emitted_text):
        tail = decoded_text[len(emitted_text) :]
        bad_pos = tail.find("\ufffd")
        if bad_pos >= 0:
            stable_tail = tail[:bad_pos]
            return stable_tail, emitted_text + stable_tail
        return tail, decoded_text

    lcp_len = 0
    max_len = min(len(decoded_text), len(emitted_text))
    while lcp_len < max_len and decoded_text[lcp_len] == emitted_text[lcp_len]:
        lcp_len += 1
    tail = decoded_text[lcp_len:]
    bad_pos = tail.find("\ufffd")
    if bad_pos >= 0:
        stable_tail = tail[:bad_pos]
        return stable_tail, decoded_text[: lcp_len + bad_pos]
    return tail, decoded_text


def log_timing_info(
    logger: logging.Logger,
    total_time: float,
    image_encode_time: float,
    prefill_time: float,
    prefill_tokens_per_sec: float,
    decode_time: float,
    decode_tokens_per_sec: float,
    sampler_time: float,
) -> None:
    """Log timing information for inference phases."""
    logger.info(f"Timing - Total: {total_time:.3f}s, Image Encode: {image_encode_time:.3f}s")
    logger.info(f"Prefill: {prefill_time:.3f}s ({prefill_tokens_per_sec:.2f} tokens/s)")
    logger.info(f"Decode: {decode_time:.3f}s ({decode_tokens_per_sec:.2f} tokens/s)")
    logger.info(f"Sampler: {sampler_time:.3f}s")
