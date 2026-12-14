from __future__ import annotations

from typing import Dict, Tuple

import torch


def patchify_siglip_tile(
    pixel_values: torch.Tensor,
    position_ids: torch.Tensor,
    patch_attention_mask: torch.Tensor,
    *,
    patch_size: int = 14,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flatten an active ``[1, 3, H, W]`` SigLIP tile into ``([active, 3*P*P], [active])``."""
    if pixel_values.ndim == 4:
        pixel_values = pixel_values[0]
    channels, height, width = pixel_values.shape
    gh, gw = height // patch_size, width // patch_size
    patches = pixel_values.reshape(channels, gh, patch_size, gw, patch_size)
    patches = patches.permute(1, 3, 0, 2, 4).reshape(gh * gw, channels * patch_size * patch_size)
    pos = position_ids.reshape(-1)
    active_mask = patch_attention_mask.reshape(-1) > 0
    if active_mask.any():
        return patches[active_mask].contiguous(), pos[active_mask].contiguous()
    return patches.contiguous(), pos.contiguous()


def build_dynamic_siglip_vision_inputs(
    pixel_values: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    patch_capacity: int,
    resampler_pos_embed: torch.Tensor | None = None,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Construct single-bucket Craft dynamic SigLIP ViT inputs."""
    active = int(pixel_values.shape[0])
    if active > patch_capacity:
        raise ValueError(f"Active patches {active} exceed patch_capacity={patch_capacity}")

    pv = torch.zeros((patch_capacity, pixel_values.shape[-1]), dtype=torch.float16)
    pv[:active] = pixel_values.to(torch.float16)
    pos = torch.zeros((patch_capacity,), dtype=torch.int32)
    pos[:active] = position_ids[:active].reshape(-1).to(torch.int32)
    attention_mask = torch.full((1, 1, 1, patch_capacity), -65504.0, dtype=torch.float16)
    attention_mask[..., :active] = 0.0
    valid_patch_mask = torch.zeros((patch_capacity,), dtype=torch.float16)
    valid_patch_mask[:active] = 1.0

    inputs: Dict[str, torch.Tensor] = {
        "pixel_values": pv,
        "position_ids": pos,
        "attention_mask": attention_mask,
        "valid_patch_mask": valid_patch_mask,
        "active_patches": torch.tensor([active], dtype=torch.int32),
    }
    if resampler_pos_embed is not None:
        rpe = torch.zeros((patch_capacity, resampler_pos_embed.shape[-1]), dtype=torch.float16)
        rpe[:active] = resampler_pos_embed[:active].to(torch.float16)
        inputs["resampler_pos_embed"] = rpe
    return inputs, active
