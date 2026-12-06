"""Artifact tensor persistence utilities."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file


def save_extra_tensors(tensors: dict[str, torch.Tensor], output_path: Path) -> Path:
    """Write runtime weights as detached, contiguous CPU tensors in a safetensors file.

    Component exporters use this for tables the runtime looks up outside the graph
    (token embeddings, per-layer embeddings, codec tables) so every family publishes
    the same layout and no export-time tensor keeps autograd state or a GPU placement.
    """
    state_dict = {name: value.detach().cpu().contiguous() for name, value in tensors.items()}
    output_path = Path(output_path)
    save_file(state_dict, str(output_path))
    return output_path
