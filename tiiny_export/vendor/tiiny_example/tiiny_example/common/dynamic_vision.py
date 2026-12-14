from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Dict

import torch


def is_dynamic_vision_config(config: Mapping[str, Any]) -> bool:
    """Return True if the package config uses single-bucket Craft dynamic ViT."""
    dyn = config.get("dynamic_vision")
    if isinstance(dyn, Mapping) and dyn.get("enabled"):
        return True
    vision = config.get("vision")
    return isinstance(vision, Mapping) and bool(vision.get("dynamic"))


def run_dynamic_vision(
    session: Any,
    inputs: Mapping[str, torch.Tensor],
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
