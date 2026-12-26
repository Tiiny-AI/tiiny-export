"""Muse constants and bounded checkpoint reads for the vocabulary tables."""

from dataclasses import dataclass

import numpy as np
import torch

from tiiny_craft.weights.quantization import SSFPQuantizer
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


@dataclass(frozen=True)
class Ones:
    width: int

    def build(self):
        return np.ones(self.width, dtype=np.float16)


@dataclass(frozen=True)
class RopeTable:
    length: int
    width: int
    theta: float
    component: str

    def build(self):
        freq = 1 / (self.theta ** (torch.arange(0, self.width, 2, dtype=torch.float32) / self.width))
        angles = torch.outer(torch.arange(self.length, dtype=torch.float32), freq)
        angles = torch.cat((angles, angles), dim=-1)
        return (angles.cos() if self.component == "cos" else angles.sin()).numpy()


@dataclass(frozen=True)
class VisionRotary:
    """Pad each half separately so rotate_half pairs the original 48 channels."""

    theta: float
    component: str

    def build(self):
        freq = 1 / (self.theta ** (torch.arange(0, 48, 2, dtype=torch.float32) / 48))
        position = torch.arange(1024)
        xy = torch.stack((position % 32, position // 32), dim=1) + 1
        angles = (xy[..., None] * freq).flatten(1)
        padded = torch.nn.functional.pad(angles, (0, 16)).repeat(1, 2)
        return (padded.cos() if self.component == "cos" else padded.sin()).numpy()


def write_embedding(model_dir, lookup, destination):
    """Keep only one FP16 output and a small conversion buffer for the 1.34B-element table."""
    import json

    from safetensors import safe_open
    from safetensors.torch import save_file

    index = model_dir / "model.safetensors.index.json"
    shard = json.loads(index.read_text())["weight_map"][lookup.source] if index.exists() else "model.safetensors"
    if (model_dir / shard).parent != model_dir or not shard.endswith(".safetensors"):
        raise ValueError("Expected a local safetensors embedding shard")
    with safe_open(model_dir / shard, framework="pt") as source:
        table = source.get_slice(lookup.source)
        if tuple(table.get_shape()) != lookup.shape or table.get_dtype() != "BF16" or lookup.scale is not None:
            raise ValueError("Expected an unscaled Muse BF16 embedding table")
        values = torch.empty(lookup.shape, dtype=torch.float16)
        for pos in range(0, len(values), 2048):
            rows = slice(pos, pos + 2048)
            values[rows].copy_(table[rows])
            if not torch.isfinite(values[rows]).all():
                raise ValueError("Muse embedding values must be finite in FP16")
    save_file({"weight": values}, str(destination))


class MuseWeightResolver(CraftWeightResolver):
    def _head_rows(self, key):
        if self._direct_source_name(key) == "lm_head.weight":
            return slice(None)
        binding = self.parameter_bindings.get(key)
        if (
            binding is None
            or not binding.absolute
            or binding.source != "lm_head.weight"
            or len(binding.transforms) != 1
            or binding.transforms[0].operation != "take"
            or binding.transforms[0].arguments[0] != 0
        ):
            return None
        return torch.tensor(binding.transforms[0].arguments[1:], dtype=torch.long)

    def _quantize_payload(self, group):
        # The regular BF16 path traverses the whole 2.7 GB table per input
        # group. On a memory-constrained Mac that can repeatedly fault it in.
        rows = None
        if group.kind == "linear" and group.source.dtype == "float16":
            rows = self._head_rows(group.source.name)
        if rows is None:
            return super()._quantize_payload(group)
        weight = self._read_tensor("lm_head.weight")
        if weight is None or weight.dtype != torch.bfloat16:
            return super()._quantize_payload(group)
        weight = weight[rows]
        if tuple(weight.shape) != group.source.shape or weight.shape[0] % 32:
            raise ValueError("Unexpected Muse output matrix dimensions")
        mantissa = np.empty(group.mantissa.shape, dtype=group.mantissa.dtype)
        scale = np.empty(group.scale.shape, dtype=group.scale.dtype)
        quantizer = SSFPQuantizer(group.bits)
        # SSFP groups span 64 inputs, so output rows are independent. Splitting
        # on a multiple of 32 avoids introducing padding between slabs.
        for pos in range(0, len(weight), 2048):
            rows = slice(pos, pos + 2048)
            payload = quantizer.quantize(weight[rows].half().numpy())
            mantissa[..., rows] = payload.mantissa
            scale[..., rows] = payload.scale
        return mantissa, scale


def write_codebooks(root, destination):
    from safetensors import safe_open
    from safetensors.torch import save_file

    tables = {}
    with safe_open(root / "model.safetensors", framework="pt") as checkpoint:
        for key in ("predecessor_codebook", "successor_codebook"):
            table = checkpoint.get_tensor("candidate_selector." + key)
            if table.shape != (202048, 256) or table.dtype != torch.bfloat16:
                raise ValueError(f"Unexpected DFlash-2 table {key}")
            tables[key] = table.half().contiguous()
            if not torch.isfinite(tables[key]).all():
                raise ValueError(f"DFlash-2 table {key} must be finite in FP16")
    save_file(tables, str(destination))


def shortlist_ids(model_dir):
    """Keep control bytes and favor English merge order for proposals only."""
    import json
    import re

    vocab = json.loads((model_dir / "tokenizer.json").read_text())["model"]["vocab"]

    def cost(pair):
        text, idx = pair
        if idx < 1024 or re.fullmatch("[ĠĊA-Za-z0-9'.,:?!()%-]+", text):
            return idx
        return idx * 2 if re.fullmatch("[ĠĊ!-~]+", text) else idx * 12

    ids = tuple(sorted(idx for _, idx in sorted(vocab.items(), key=cost)[:49152]))
    if len(set(ids)) != 49152 or ids[0] != 0 or ids[-1] >= 200000:
        raise ValueError("Unexpected Muse vocabulary for the draft shortlist")
    return ids


def write_shortlist(ids, destination):
    from safetensors.torch import save_file

    save_file({"tokens": torch.tensor(ids, dtype=torch.long)}, str(destination))
