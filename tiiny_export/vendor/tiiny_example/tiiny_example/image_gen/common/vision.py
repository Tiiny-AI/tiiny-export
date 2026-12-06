"""Host inputs for the Qwen3-VL vision graphs used by image generators."""

import torch

from .tensors import pad_tokens


def vision_inputs(patches, grids, capacity, side=48, block_mask=False):
    count = patches.shape[0]
    if count > capacity:
        raise ValueError("Reference patches exceed the vision graph capacity")
    indices = torch.zeros(4, capacity, dtype=torch.long)
    weights = torch.zeros(4, capacity)
    rotary = torch.zeros(capacity, 2, dtype=torch.long)
    mask = torch.full((1, 1, capacity if block_mask else 1, capacity), -65504.0)
    offset = 0
    for t, h, w in grids.tolist():
        if t != 1 or h % 2 or w % 2:
            raise ValueError("Expected single-frame images with even vision grids")
        rows, cols = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")

        def order(x):
            return x.reshape(h // 2, 2, w // 2, 2).permute(0, 2, 1, 3).flatten()

        row, col = order(rows), order(cols)
        rh, cw = (
            torch.linspace(0, side - 1, h)[row],
            torch.linspace(0, side - 1, w)[col],
        )
        r0, c0 = rh.long(), cw.long()
        r1, c1 = (r0 + 1).clamp(max=side - 1), (c0 + 1).clamp(max=side - 1)
        dr, dc = rh - r0, cw - c0
        end = offset + h * w
        indices[:, offset:end] = torch.stack([r0 * side + c0, r0 * side + c1, r1 * side + c0, r1 * side + c1])
        weights[:, offset:end] = torch.stack([(1 - dr) * (1 - dc), (1 - dr) * dc, dr * (1 - dc), dr * dc])
        rotary[offset:end] = torch.stack([row, col], dim=-1)
        if block_mask:
            mask[..., offset:end, offset:end] = 0
        offset = end
    if offset != count:
        raise ValueError("Processor grids disagree with the reference patch count")
    if block_mask:
        mask[..., count:, 0] = 0
    else:
        mask[..., :count] = 0
    valid = torch.zeros(capacity, 1)
    valid[:count] = 1
    return [pad_tokens(patches, capacity, dim=0), indices, weights, rotary, mask, valid]
