"""Build the fixed-shape six-input contract for Qwen3-VL Vision HMMs."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tiiny_example.architectures.qwen3_vl.image_processor import ImageBucket, LogicalImage


@dataclass(frozen=True)
class VisionInputBundle:
    """Vision inputs plus the indices needed to remove right/bottom padding."""

    inputs: dict[str, torch.Tensor]
    bucket: ImageBucket
    logical_grid_thw: torch.Tensor
    compact_indices: torch.Tensor
    logical_image_tokens: int


def _patch_sequence_index(row: int, col: int, grid_w: int, merge_size: int) -> int:
    """Match Qwen2/Qwen3 patchify order: merge block, then intra-block patch."""
    block_w = grid_w // merge_size
    block_row, intra_row = divmod(row, merge_size)
    block_col, intra_col = divmod(col, merge_size)
    return ((block_row * block_w + block_col) * merge_size + intra_row) * merge_size + intra_col


def _interpolation_values(position: float, num_grid_per_side: int) -> tuple[int, int, float]:
    floor_value = int(position)
    ceil_value = min(floor_value + 1, num_grid_per_side - 1)
    return floor_value, ceil_value, position - floor_value


def _set_position_interpolation(
    pos_indices: torch.Tensor,
    pos_weights: torch.Tensor,
    sequence_index: int,
    row: int,
    col: int,
    logical_h: int,
    logical_w: int,
    num_grid_per_side: int,
) -> None:
    # This deliberately mirrors fast_pos_embed_interpolate() in the exporter.
    h_position = float(torch.linspace(0, num_grid_per_side - 1, logical_h)[row].item())
    w_position = float(torch.linspace(0, num_grid_per_side - 1, logical_w)[col].item())
    h_floor, h_ceil, dh = _interpolation_values(h_position, num_grid_per_side)
    w_floor, w_ceil, dw = _interpolation_values(w_position, num_grid_per_side)

    base_h = h_floor * num_grid_per_side
    base_h_ceil = h_ceil * num_grid_per_side
    indices = (
        base_h + w_floor,
        base_h + w_ceil,
        base_h_ceil + w_floor,
        base_h_ceil + w_ceil,
    )
    weights = (
        (1 - dh) * (1 - dw),
        (1 - dh) * dw,
        dh * (1 - dw),
        dh * dw,
    )
    pos_indices[:, sequence_index] = torch.tensor(indices, dtype=torch.long, device=pos_indices.device)
    pos_weights[:, sequence_index] = torch.tensor(weights, dtype=pos_weights.dtype, device=pos_weights.device)


def build_vision_inputs(
    pixel_values: torch.Tensor,
    logical_image: LogicalImage,
    bucket: ImageBucket,
    *,
    num_grid_per_side: int = 48,
    dtype: torch.dtype = torch.float16,
) -> VisionInputBundle:
    """Construct all six inputs required by the exported Vision HMM.

    ``pixel_values`` must already be patchified from the padded bucket canvas.
    The logical image occupies the top-left of that canvas; only its output
    merge blocks are returned to the LLM.
    """
    patch_size = bucket.patch_size
    merge_size = bucket.merge_size
    bucket_h = bucket.height // patch_size
    bucket_w = bucket.width // patch_size
    logical_h = logical_image.grid_h
    logical_w = logical_image.grid_w

    if bucket_h % merge_size or bucket_w % merge_size:
        raise ValueError(f"Bucket grid {(bucket_h, bucket_w)} is not merge-aligned")
    if logical_h % merge_size or logical_w % merge_size:
        raise ValueError(f"Logical grid {(logical_h, logical_w)} is not merge-aligned")
    if logical_h > bucket_h or logical_w > bucket_w:
        raise ValueError(f"Logical grid {(logical_h, logical_w)} does not fit bucket {(bucket_h, bucket_w)}")

    expected_patches = bucket_h * bucket_w
    pixel_values = torch.as_tensor(pixel_values)
    if pixel_values.ndim == 3 and pixel_values.shape[0] == 1:
        pixel_values = pixel_values.squeeze(0)
    if pixel_values.ndim != 2 or pixel_values.shape[0] != expected_patches:
        raise ValueError(
            f"Expected patchified pixels with shape [{expected_patches}, patch_dim], got {tuple(pixel_values.shape)}"
        )
    pixel_values = pixel_values.to(dtype=dtype).contiguous()

    pos_indices = torch.zeros((4, expected_patches), dtype=torch.long)
    pos_weights = torch.zeros((4, expected_patches), dtype=dtype)
    rotary_pos_ids = torch.zeros((expected_patches, 2), dtype=torch.long)
    valid_patch_mask = torch.zeros((expected_patches, 1), dtype=dtype)

    for row in range(logical_h):
        for col in range(logical_w):
            sequence_index = _patch_sequence_index(row, col, bucket_w, merge_size)
            _set_position_interpolation(
                pos_indices,
                pos_weights,
                sequence_index,
                row,
                col,
                logical_h,
                logical_w,
                num_grid_per_side,
            )
            rotary_pos_ids[sequence_index] = torch.tensor((row, col), dtype=torch.long)
            valid_patch_mask[sequence_index, 0] = 1

    attention_mask = torch.zeros((1, 1, 1, expected_patches), dtype=dtype)
    attention_mask[..., valid_patch_mask[:, 0] == 0] = torch.finfo(dtype).min

    bucket_block_w = bucket_w // merge_size
    compact_indices = torch.tensor(
        [
            block_row * bucket_block_w + block_col
            for block_row in range(logical_h // merge_size)
            for block_col in range(logical_w // merge_size)
        ],
        dtype=torch.long,
    )
    logical_image_tokens = (logical_h // merge_size) * (logical_w // merge_size)
    if logical_image_tokens != logical_image.grid_h * logical_image.grid_w // merge_size**2:
        raise AssertionError("Logical image token count calculation is inconsistent")

    logical_grid_thw = torch.tensor([[1, logical_h, logical_w]], dtype=torch.long)
    return VisionInputBundle(
        inputs={
            "hidden_states": pixel_values,
            "pos_indices": pos_indices,
            "pos_weights": pos_weights,
            "rotary_pos_ids": rotary_pos_ids,
            "attention_mask": attention_mask,
            "valid_patch_mask": valid_patch_mask,
        },
        bucket=bucket,
        logical_grid_thw=logical_grid_thw,
        compact_indices=compact_indices,
        logical_image_tokens=logical_image_tokens,
    )


def compact_vision_output(output: torch.Tensor, compact_indices: torch.Tensor) -> torch.Tensor:
    """Select logical merge blocks from one fixed-bucket Vision output."""
    output = torch.as_tensor(output)
    if output.ndim == 3 and output.shape[0] == 1:
        output = output.squeeze(0)
    if output.ndim != 2:
        raise ValueError(f"Expected Vision output [image_tokens, hidden], got {tuple(output.shape)}")
    if compact_indices.numel() and int(compact_indices.max().item()) >= output.shape[0]:
        raise ValueError(
            f"Compact index {int(compact_indices.max().item())} exceeds Vision output length {output.shape[0]}"
        )
    return output.index_select(0, compact_indices.to(device=output.device))
