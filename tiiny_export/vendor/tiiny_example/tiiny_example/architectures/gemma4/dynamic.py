from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F


def build_dynamic_gemma4_vision_inputs(
    pixel_values: torch.Tensor,
    position_ids: torch.Tensor,
    vision_cfg: Mapping[str, Any],
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Construct single-bucket Craft dynamic Gemma4 ViT inputs (``encoder`` or ``unified``)."""
    capacity = int(vision_cfg["patch_capacity"])
    output_capacity = int(vision_cfg["output_capacity"])
    if pixel_values.ndim == 3:
        pixel_values = pixel_values[0]
    if position_ids.ndim == 3:
        position_ids = position_ids[0]
    valid = (position_ids >= 0).all(-1)
    active = int(valid.sum().item())
    if active > capacity:
        raise ValueError(f"Active patches {active} exceed patch_capacity={capacity}")

    pv = torch.zeros((capacity, pixel_values.shape[-1]), dtype=torch.float16)
    pv[:active] = pixel_values[:active].to(torch.float16)
    pos = torch.zeros((capacity, 2), dtype=torch.int32)
    pos[:active] = position_ids[:active].clamp(min=0).to(torch.int32)
    pos_x = pos[:, 0].contiguous()
    pos_y = pos[:, 1].contiguous()
    valid_mask = torch.zeros((capacity,), dtype=torch.float16)
    valid_mask[:active] = 1.0
    active_t = torch.tensor([active], dtype=torch.int32)

    if vision_cfg.get("architecture") == "unified":
        return (
            {
                "pixel_values": pv,
                "pos_x": pos_x,
                "pos_y": pos_y,
                "valid_patch_mask": valid_mask,
                "active_patches": active_t,
            },
            torch.arange(active, dtype=torch.long),
        )

    aligned = int(vision_cfg.get("aligned_head_dim", vision_cfg["head_dim"]))
    half = int(vision_cfg["head_dim"]) // 2
    inv = 1.0 / (float(vision_cfg["rope_theta"]) ** (torch.arange(0, half, 2, dtype=torch.float32) / half))
    ang_x = pos[:active, 0:1].float() * inv[None, :]
    ang_y = pos[:active, 1:2].float() * inv[None, :]
    base_half = torch.cat((ang_x, ang_y), dim=-1)
    if base_half.shape[-1] < aligned // 2:
        base_half = F.pad(base_half, (0, aligned // 2 - base_half.shape[-1]))
    angles = torch.zeros((capacity, aligned), dtype=torch.float32)
    angles[:active] = torch.cat((base_half, base_half), dim=-1)
    cos = angles.cos().to(torch.float16).reshape(1, 1, capacity, aligned)
    sin = angles.sin().to(torch.float16).reshape(1, 1, capacity, aligned)

    attention = torch.full((1, 1, 1, capacity), -65504.0, dtype=torch.float16)
    attention[..., :active] = 0.0

    k = int(vision_cfg["pooling_kernel_size"])
    width = int(pos[:active, 0].max().item()) + 1 if active else k
    groups = pos[:active, 0] // k + (width // k) * (pos[:active, 1] // k)
    pool = torch.zeros((1, output_capacity, capacity), dtype=torch.float16)
    for idx in range(active):
        pool[0, int(groups[idx].item()), idx] = 1.0 / (k * k)
    compact_indices = torch.nonzero(pool[0].abs().sum(-1) > 0, as_tuple=False).flatten()

    return (
        {
            "pixel_values": pv,
            "pos_x": pos_x,
            "pos_y": pos_y,
            "valid_patch_mask": valid_mask,
            "rope_cos": cos,
            "rope_sin": sin,
            "attention_mask": attention,
            "pooling_weights": pool,
            "active_patches": active_t,
        },
        compact_indices,
    )
