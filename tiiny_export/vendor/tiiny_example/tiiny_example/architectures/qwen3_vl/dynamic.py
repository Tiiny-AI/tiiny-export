from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F


def _interp_1d(count: int, num_grid: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos = torch.linspace(0, num_grid - 1, count, dtype=torch.float32)
    idx0 = pos.long()
    idx1 = (idx0 + 1).clamp(max=num_grid - 1)
    frac = pos - idx0.float()
    return idx0, idx1, frac


def resolve_qwen_vision_head_dims(
    config: Mapping[str, Any],
    *,
    model_dir: str | Path | None = None,
    session: Any | None = None,
    default_head_dim: int = 72,
) -> Tuple[int, int]:
    """Return ``(head_dim, aligned_head_dim)`` for Qwen-family dynamic ViT packages."""
    dyn = config.get("dynamic_vision")
    dyn_map = dyn if isinstance(dyn, Mapping) else {}
    head_dim = config.get("vision_head_dim") or dyn_map.get("head_dim")
    if head_dim is None and model_dir is not None and config.get("hf_model_path"):
        hf_cfg_path = Path(model_dir) / str(config["hf_model_path"]) / "config.json"
        if hf_cfg_path.is_file():
            try:
                hf_cfg = json.loads(hf_cfg_path.read_text(encoding="utf-8"))
            except Exception:
                hf_cfg = {}
            vision_cfg = hf_cfg.get("vision_config") if isinstance(hf_cfg, Mapping) else None
            if isinstance(vision_cfg, Mapping):
                if vision_cfg.get("head_dim") is not None:
                    head_dim = int(vision_cfg["head_dim"])
                elif vision_cfg.get("hidden_size") and vision_cfg.get("num_heads"):
                    head_dim = int(vision_cfg["hidden_size"]) // int(vision_cfg["num_heads"])

    aligned_dim = config.get("vision_aligned_head_dim") or dyn_map.get("aligned_head_dim")
    if aligned_dim is None and session is not None and hasattr(session, "has_input") and session.has_input("rope_cos"):
        aligned_dim = int(session.input_shape("rope_cos")[-1])

    if head_dim is None:
        head_dim = 64 if aligned_dim is not None and int(aligned_dim) == 64 else default_head_dim
    head_dim_int = int(head_dim)
    aligned_int = int(aligned_dim) if aligned_dim is not None else ((head_dim_int + 63) // 64) * 64
    return head_dim_int, aligned_int


def build_dynamic_qwen_vision_inputs(
    pixel_values: torch.Tensor,
    grid_thw: Tuple[int, int, int] | Sequence[int],
    *,
    patch_capacity: int,
    num_grid_per_side: int,
    head_dim: int,
    aligned_head_dim: int,
    merge_size: int = 2,
    rope_theta: float = 10000.0,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Construct single-bucket Craft dynamic Qwen3-VL / Qwen3.5 ViT inputs.

    Returns ``(inputs_dict, active_merged_tokens)``.
    """
    _, gh, gw = (int(v) for v in grid_thw)
    if gh % merge_size or gw % merge_size:
        raise ValueError(f"Logical grid {(gh, gw)} must be divisible by merge_size={merge_size}")
    active = gh * gw
    if active > patch_capacity:
        raise ValueError(f"Active patches {active} exceed patch_capacity={patch_capacity}")

    pv = torch.zeros((patch_capacity, pixel_values.shape[-1]), dtype=torch.float16)
    pv[:active] = pixel_values[:active].to(torch.float16)

    h0, h1, dh = _interp_1d(gh, num_grid_per_side)
    w0, w1, dw = _interp_1d(gw, num_grid_per_side)
    pos_indices = torch.zeros((patch_capacity * 4,), dtype=torch.int32)
    pos_weights = torch.zeros((patch_capacity * 4,), dtype=torch.float16)

    rope_half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rope_half, 2, dtype=torch.float32) / rope_half))
    freqs = torch.outer(torch.arange(max(gh, gw), dtype=torch.float32), inv_freq)
    rope_angles = torch.zeros((patch_capacity, aligned_head_dim), dtype=torch.float32)

    pad_half = (aligned_head_dim - head_dim) // 2
    seq = 0
    for br in range(gh // merge_size):
        for bc in range(gw // merge_size):
            for ir in range(merge_size):
                for ic in range(merge_size):
                    r = br * merge_size + ir
                    c = bc * merge_size + ic
                    base = seq * 4
                    pos_indices[base : base + 4] = torch.tensor(
                        [
                            int(h0[r]) * num_grid_per_side + int(w0[c]),
                            int(h0[r]) * num_grid_per_side + int(w1[c]),
                            int(h1[r]) * num_grid_per_side + int(w0[c]),
                            int(h1[r]) * num_grid_per_side + int(w1[c]),
                        ],
                        dtype=torch.int32,
                    )
                    hr, wr = float(dh[r]), float(dw[c])
                    pos_weights[base : base + 4] = torch.tensor(
                        [(1 - hr) * (1 - wr), (1 - hr) * wr, hr * (1 - wr), hr * wr],
                        dtype=torch.float16,
                    )
                    half_vec = torch.cat((freqs[r], freqs[c]), dim=-1)
                    if pad_half > 0:
                        half_vec = F.pad(half_vec, (0, pad_half))
                    rope_angles[seq] = torch.cat((half_vec, half_vec), dim=-1)
                    seq += 1

    rope_cos = torch.zeros((1, 1, patch_capacity, aligned_head_dim), dtype=torch.float16)
    rope_sin = torch.zeros((1, 1, patch_capacity, aligned_head_dim), dtype=torch.float16)
    rope_cos[0, 0, :active] = rope_angles[:active].cos().to(torch.float16)
    rope_sin[0, 0, :active] = rope_angles[:active].sin().to(torch.float16)

    attention_mask = torch.full((1, 1, 1, patch_capacity), -65504.0, dtype=torch.float16)
    attention_mask[..., :active] = 0.0
    valid_patch_mask = torch.zeros((patch_capacity,), dtype=torch.float16)
    valid_patch_mask[:active] = 1.0
    active_patches = torch.tensor([active], dtype=torch.int32)

    return (
        {
            "pixel_values": pv,
            "pos_indices": pos_indices,
            "pos_weights": pos_weights,
            "rope_cos": rope_cos,
            "rope_sin": rope_sin,
            "attention_mask": attention_mask,
            "valid_patch_mask": valid_patch_mask,
            "active_patches": active_patches,
        },
        active // (merge_size * merge_size),
    )
