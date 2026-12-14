"""Host inputs for Gemma4 fixed-capacity vision graphs."""

import torch


def build_vision_inputs(pixel_values, position_ids, metadata):
    capacity = metadata["patch_capacity"]
    output_capacity = metadata["output_capacity"]
    count = pixel_values.shape[1]
    if count > capacity:
        raise ValueError("Image patches exceed the exported vision capacity")
    valid = (position_ids >= 0).all(-1)
    pixels = torch.zeros((1, capacity, pixel_values.shape[-1]), dtype=pixel_values.dtype)
    pixels[:, :count] = pixel_values
    positions = torch.zeros((1, capacity, 2), dtype=torch.long)
    positions[:, :count] = position_ids.clamp(min=0)
    patch_mask = torch.zeros((1, capacity, 1), dtype=pixel_values.dtype)
    patch_mask[:, :count, 0] = valid
    if metadata.get("architecture") == "unified":
        compact = torch.nonzero(valid[0], as_tuple=False).flatten()
        return {"pixel_values": pixels, "position_ids": positions, "valid_patch_mask": patch_mask}, compact
    attention = torch.zeros((1, 1, 1, capacity), dtype=pixel_values.dtype)
    attention.masked_fill_(patch_mask[:, :, 0][:, None, None, :] == 0, torch.finfo(pixel_values.dtype).min)
    dimension = metadata["head_dim"] // 2
    inv_freq = 1 / (metadata["rope_theta"] ** (torch.arange(0, dimension, 2).float() / dimension))
    angles = positions.float().unsqueeze(-1) * inv_freq
    angles = torch.cat((angles[:, :, 0], angles[:, :, 1]), dim=-1)
    aligned = metadata.get("aligned_head_dim", metadata["head_dim"])
    half_angles = torch.zeros((1, capacity, aligned // 2), dtype=torch.float32)
    half_angles[:, :, : angles.shape[-1]] = angles
    angles = torch.cat((half_angles, half_angles), dim=-1).unsqueeze(1)
    pool = torch.zeros((1, output_capacity, capacity), dtype=pixel_values.dtype)
    k = metadata["pooling_kernel_size"]
    valid_positions = position_ids[valid]
    width = int(valid_positions[:, 0].max()) + 1
    groups = positions[0, :count, 0] // k + (width // k) * (positions[0, :count, 1] // k)
    indices = torch.nonzero(valid[0], as_tuple=False).flatten()
    pool[0, groups[indices], indices] = 1 / (k * k)
    compact_indices = torch.nonzero(pool[0].abs().sum(-1) > 0, as_tuple=False).flatten()
    return {
        "pixel_values": pixels,
        "position_ids": positions,
        "valid_patch_mask": patch_mask,
        "rope_cos": angles.cos().to(pixel_values.dtype),
        "rope_sin": angles.sin().to(pixel_values.dtype),
        "attention_mask": attention,
        "pooling_weights": pool,
    }, compact_indices
