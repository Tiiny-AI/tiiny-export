"""Offline weight and constant derivations for Unlimited-SVG Craft graphs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


_SAM_POS_EMBED_RE = re.compile(r"^(.+)\.pos_embed\.resized\.(\d+)$")
_SAM_REL_POS_RE = re.compile(r"^(.+)\.rel_pos_(h|w)\.table\.(\d+)$")
_CLIP_POS_EMBED_RE = re.compile(r"^(.+)\.position_embedding\.resized\.(\d+)$")


@dataclass(frozen=True)
class RopeTable:
    """Half-rotate RoPE cos/sin table builder for Unlimited-SVG text_encoder."""

    length: int
    head_dim: int
    rope_theta: float
    component: Literal["cos", "sin"]

    def build(self) -> np.ndarray:
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        positions = torch.arange(self.length, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        value = emb.cos() if self.component == "cos" else emb.sin()
        return np.ascontiguousarray(value.to(dtype=torch.float16).numpy())


def derive_sam_pos_embed(abs_pos: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Bicubic-resize SAM absolute positional embeddings [1, Hs, Ws, C] -> [1, grid, grid, C] in FP32."""
    if abs_pos.shape[1] == grid_size and abs_pos.shape[2] == grid_size:
        return abs_pos.to(torch.float32).contiguous()
    resized = F.interpolate(
        abs_pos.detach().to(torch.float32).permute(0, 3, 1, 2),
        size=(grid_size, grid_size),
        mode="bicubic",
        antialias=True,
        align_corners=False,
    )
    return resized.permute(0, 2, 3, 1).contiguous()


def derive_sam_rel_pos_table(rel_pos: torch.Tensor, size: int) -> torch.Tensor:
    """Build [size, head_dim, size] decomposed relative positional table from [L, head_dim]."""
    max_rel_dist = 2 * size - 1
    rel_fp32 = rel_pos.detach().to(torch.float32)
    if rel_fp32.shape[0] != max_rel_dist:
        resized = F.interpolate(
            rel_fp32.reshape(1, rel_fp32.shape[0], -1).permute(0, 2, 1),
            size=max_rel_dist,
            mode="linear",
        )
        rel_fp32 = resized.reshape(-1, max_rel_dist).permute(1, 0)
    coords = torch.arange(size, dtype=torch.long)
    relative_coords = coords[:, None] - coords[None, :] + (size - 1)
    # Shape: [size, size, head_dim] -> [size, head_dim, size] for matmul(r_q, table)
    return rel_fp32[relative_coords].permute(0, 2, 1).contiguous()


def derive_clip_pos_embed(pos_weight: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Bicubic-resize CLIP position_embedding [1 + S*S, C] -> [1, 1 + grid*grid, C] in FP32."""
    w = pos_weight.detach().to(torch.float32)
    cls_token = w[:1]
    old_pos = w[1:]
    dim = int(w.shape[1])
    src_size = int(round(float(old_pos.shape[0]) ** 0.5))
    if src_size * src_size != old_pos.shape[0]:
        raise ValueError(f"Expected square CLIP position grid, got {old_pos.shape[0]} tokens")
    if src_size != grid_size:
        old_grid = old_pos.reshape(1, src_size, src_size, dim).permute(0, 3, 1, 2).contiguous()
        new_grid = F.interpolate(
            old_grid,
            size=(grid_size, grid_size),
            mode="bicubic",
            antialias=True,
            align_corners=False,
        )
        new_pos = new_grid.permute(0, 2, 3, 1).reshape(grid_size * grid_size, dim)
    else:
        new_pos = old_pos
    return torch.cat((cls_token, new_pos), dim=0).unsqueeze(0).contiguous()


class UnlimitedSVGWeightResolver(CraftWeightResolver):
    """Resolve virtual resized positional and relative-position tables offline."""

    @staticmethod
    def _parse_virtual_key(name: str) -> tuple[str, str, int] | None:
        m = _SAM_POS_EMBED_RE.match(name)
        if m:
            return ("sam_pos_embed", f"{m.group(1)}.pos_embed", int(m.group(2)))
        m = _SAM_REL_POS_RE.match(name)
        if m:
            return ("sam_rel_pos", f"{m.group(1)}.rel_pos_{m.group(2)}", int(m.group(3)))
        m = _CLIP_POS_EMBED_RE.match(name)
        if m:
            return ("clip_pos_embed", f"{m.group(1)}.position_embedding.weight", int(m.group(2)))
        return None

    def source_tensor_meta(self, name: str) -> tuple[str | None, str, list[int], str] | None:
        if self._parse_virtual_key(name) is not None:
            return None
        return super().source_tensor_meta(name)

    def source_fingerprint(self, name: str) -> str:
        parsed = self._parse_virtual_key(name)
        if parsed is None:
            return super().source_fingerprint(name)
        kind, raw_key, size = parsed
        digest = hashlib.sha256()
        digest.update(f"unlimited_svg:{kind}:{size}:".encode())
        digest.update(super().source_fingerprint(raw_key).encode())
        return digest.hexdigest()

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        parsed = self._parse_virtual_key(name)
        if parsed is None:
            return super()._read(name, cache=cache)
        if cache:
            with self._lock:
                cached = self._raw.get(name)
                if cached is not None:
                    return cached
        kind, raw_key, size = parsed
        raw_tensor = torch.from_numpy(np.array(super()._read(raw_key, cache=cache), copy=True))
        if kind == "sam_pos_embed":
            derived = derive_sam_pos_embed(raw_tensor, size)
        elif kind == "sam_rel_pos":
            derived = derive_sam_rel_pos_table(raw_tensor, size)
        else:
            derived = derive_clip_pos_embed(raw_tensor, size)
        value = np.ascontiguousarray(derived.numpy())
        if cache:
            with self._lock:
                self._raw[name] = value
        return value
