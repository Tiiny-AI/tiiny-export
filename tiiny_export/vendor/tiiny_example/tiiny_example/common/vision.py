"""Shared vision preprocessing, dynamic single-bucket Craft ViT helpers, and streaming utilities."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def scale_image_to_available_sizes(
    image: Image.Image,
    size_candidates: Iterable[Tuple[int, int]],
    logger=None,
) -> Image.Image:
    """Resize image to the best matching size among available model input sizes."""
    candidates = list(size_candidates)
    if not candidates:
        return image

    image_ratio = image.width / image.height
    image_area = image.width * image.height

    best_ratio = float("inf")
    scored_candidates = []
    for model_width, model_height in candidates:
        model_ratio = model_width / model_height
        model_area = model_width * model_height
        ratio_delta = abs(math.log(image_ratio) - math.log(model_ratio))
        area_delta = abs(math.log(image_area) - math.log(model_area))
        scored_candidates.append(((model_width, model_height), ratio_delta, area_delta))
        if ratio_delta < best_ratio:
            best_ratio = ratio_delta

    eps = 1e-12
    best_ratio_candidates = [c for c in scored_candidates if c[1] <= best_ratio + eps]
    best = min(best_ratio_candidates, key=lambda x: (x[2], x[0][0] * x[0][1]))
    best_w, best_h = best[0]

    if (best_w != image.width or best_h != image.height) and logger is not None:
        logger.warning(f"Scaling input image from {image.width}x{image.height} to {best_w}x{best_h}")

    return image.resize((best_w, best_h))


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


def build_vision_chat_messages(image: Image.Image, prompt: str) -> List[Dict]:
    """Build single-turn vision chat messages for OCR-style models."""
    return [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}]}]


def preprocess_vision_inputs(
    processor,
    messages: List[Dict],
    images: List[Image.Image],
    logger: Optional[logging.Logger] = None,
) -> Dict[str, torch.Tensor]:
    """Apply chat template and run processor to get model inputs."""
    text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    if logger is not None:
        logger.debug(f"Processed text: {text}")
        logger.debug(f"image shape: {images[0].size}")
    return processor(text=text, images=images, return_tensors="pt")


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


def is_dynamic_vision_config(config: Mapping[str, Any]) -> bool:
    """Return True if the package config uses single-bucket Craft dynamic ViT."""
    dyn = config.get("dynamic_vision")
    if isinstance(dyn, Mapping) and dyn.get("enabled"):
        return True
    vision = config.get("vision")
    return isinstance(vision, Mapping) and bool(vision.get("dynamic"))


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


def run_dynamic_vision(
    session: Any,
    inputs: Mapping[str, Any],
    *,
    family: str,
    active_tokens: int,
    query_num: int | None = None,
    valid_indices: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    """Execute a dynamic single-bucket Craft ViT graph and slice valid outputs."""
    if hasattr(session, "port_map"):
        outputs = session.run_named(inputs)
    else:
        ordered = [inputs[name] for name in session.input_names]
        raw = session.forward(ordered)
        outputs = dict(zip(session.output_names, raw))

    sliced: Dict[str, torch.Tensor] = {}
    for name, tensor in outputs.items():
        if family == "qwen_vl":
            sliced[name] = tensor[:active_tokens].clone()
        elif family == "siglip_resampler":
            sliced[name] = tensor[:, :query_num].clone() if query_num is not None else tensor.clone()
        elif family == "siglip_merger_4x":
            sliced[name] = tensor[: active_tokens // 4].clone()
        elif family in ("gemma4_encoder", "gemma4_unified"):
            idx = valid_indices if valid_indices is not None else slice(None, active_tokens)
            sliced[name] = tensor[:, idx].clone() if tensor.ndim == 3 else tensor[idx].clone()
        else:
            raise ValueError(f"Unsupported dynamic vision family: {family!r}")
    return sliced
