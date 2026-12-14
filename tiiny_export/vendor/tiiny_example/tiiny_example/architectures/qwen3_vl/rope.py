"""Qwen3-VL multimodal rotary-position helpers."""

from __future__ import annotations

import torch


def find_image_token_spans(input_ids: torch.Tensor, image_token_id: int) -> list[tuple[int, int]]:
    """Return contiguous ``[start, end)`` spans occupied by image tokens."""
    ids = input_ids.reshape(-1)
    positions = torch.nonzero(ids == image_token_id, as_tuple=False).flatten().tolist()
    if not positions:
        return []

    spans: list[tuple[int, int]] = []
    start = previous = positions[0]
    for position in positions[1:]:
        if position != previous + 1:
            spans.append((start, previous + 1))
            start = position
        previous = position
    spans.append((start, previous + 1))
    return spans


def get_mrope_position_ids(
    input_ids: torch.Tensor,
    image_grid_thw: torch.Tensor | None,
    image_token_id: int,
    spatial_merge_size: int = 2,
) -> torch.Tensor:
    """Build Qwen3-VL time/height/width position ids for one prompt.

    The returned shape is ``[3, 1, sequence_length]``. ``image_grid_thw`` must
    describe the unpadded logical image grids, not the selected square bucket.
    """
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"Only batch size 1 is supported, got input_ids.shape={tuple(input_ids.shape)}")

    device = input_ids.device
    seq_len = input_ids.shape[1]
    spans = find_image_token_spans(input_ids[0], image_token_id)
    if image_grid_thw is None:
        if spans:
            raise ValueError("image_grid_thw is required when image tokens are present")
        positions = torch.arange(seq_len, device=device, dtype=torch.long)
        return positions.view(1, 1, -1).expand(3, 1, -1)

    image_grid_thw = torch.as_tensor(image_grid_thw, device=device, dtype=torch.long).reshape(-1, 3)
    if len(spans) != image_grid_thw.shape[0]:
        raise ValueError(
            f"Found {len(spans)} image token spans but image_grid_thw has {image_grid_thw.shape[0]} entries"
        )

    position_ids = torch.empty((3, seq_len), dtype=torch.long, device=device)
    cursor = 0
    next_text_position = 0

    for span_index, (image_start, image_end) in enumerate(spans):
        if image_start < cursor:
            raise ValueError("Image token spans are not ordered")

        text_len = image_start - cursor
        if text_len:
            text_positions = torch.arange(text_len, device=device, dtype=torch.long) + next_text_position
            position_ids[:, cursor:image_start] = text_positions.unsqueeze(0)
            next_text_position = int(text_positions[-1].item()) + 1

        t, h, w = (int(value) for value in image_grid_thw[span_index].tolist())
        if h % spatial_merge_size or w % spatial_merge_size:
            raise ValueError(
                f"Logical image grid {(t, h, w)} is not divisible by spatial_merge_size={spatial_merge_size}"
            )
        llm_h = h // spatial_merge_size
        llm_w = w // spatial_merge_size
        expected_tokens = t * llm_h * llm_w
        if image_end - image_start != expected_tokens:
            raise ValueError(
                f"Image span length {image_end - image_start} does not match logical grid token count "
                f"{expected_tokens} for {(t, h, w)}"
            )

        t_index = torch.arange(t, device=device, dtype=torch.long).view(-1, 1)
        t_index = t_index.expand(-1, llm_h * llm_w).flatten()
        h_index = torch.arange(llm_h, device=device, dtype=torch.long).view(1, -1, 1)
        h_index = h_index.expand(t, -1, llm_w).flatten()
        w_index = torch.arange(llm_w, device=device, dtype=torch.long).view(1, 1, -1)
        w_index = w_index.expand(t, llm_h, -1).flatten()
        image_positions = torch.stack((t_index, h_index, w_index), dim=0) + next_text_position
        position_ids[:, image_start:image_end] = image_positions
        next_text_position = int(image_positions.max().item()) + 1
        cursor = image_end

    if cursor < seq_len:
        text_positions = torch.arange(seq_len - cursor, device=device, dtype=torch.long) + next_text_position
        position_ids[:, cursor:] = text_positions.unsqueeze(0)

    return position_ids.unsqueeze(1)


def get_decode_position_ids(prefill_position_ids: torch.Tensor, step: int = 1) -> torch.Tensor:
    """Return one decode position, continuing after the prefill maximum."""
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}")
    base = int(prefill_position_ids.max().item()) + step
    return torch.full((3, 1, 1), base, dtype=torch.long, device=prefill_position_ids.device)
