"""Materialize SDK bundles and row lookup assets without runtime package orchestration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from ..component_spec import CraftBundle, CraftComponent, CraftGraph, CraftWeightPackage


_TORCH_DTYPES: dict[str, torch.dtype] = {
    "torch.float16": torch.float16,
    "float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
    "float32": torch.float32,
}


@dataclass(frozen=True)
class LookupAsset:
    """A checkpoint table indexed by the runtime, with optional scaling, zero-prefixing, or multi-tensor layout."""

    source: str = ""
    shape: tuple[int, ...] = ()
    scale: float | None = None
    target_key: str = "weight"
    dtype: str = "torch.float16"
    prepend_zeros: bool = False
    tensors: dict[str, dict[str, Any]] | None = None


def _build_lookup_tensor(
    resolver,
    *,
    source: str,
    shape: tuple[int, ...],
    dtype_name: str,
    scale: float | None = None,
    prepend_zeros: bool = False,
) -> torch.Tensor:
    target_dtype = _TORCH_DTYPES.get(dtype_name)
    if target_dtype is None:
        raise ValueError(f"unsupported lookup asset dtype {dtype_name!r} for {source!r}")
    values = torch.from_numpy(resolver.read_checkpoint(source).copy()).to(target_dtype).contiguous()
    if prepend_zeros:
        values = torch.cat((torch.zeros_like(values), values), dim=0).contiguous()
    if tuple(values.shape) != tuple(shape) or not torch.isfinite(values).all():
        raise ValueError(f"{source}: embedding must be finite and match {shape}, got {tuple(values.shape)}")
    if scale is not None:
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("embedding_scale must be finite and positive")
        values = (values * torch.tensor(scale, dtype=target_dtype)).contiguous()
        if not torch.isfinite(values).all():
            raise ValueError("scaled embedding is not finite")
    return values


def materialize_lookup_assets(
    resolver,
    lookups: dict[str, LookupAsset],
    output_dir: str | Path,
) -> dict[str, str]:
    """Export row-lookup tables to safetensors and return {target_name: relative_path}."""
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for name, asset in lookups.items():
        if Path(name).name != name or "\\" in name or not name.endswith(".safetensors") or name in written:
            raise ValueError(f"invalid or duplicate lookup asset filename: {name!r}")
        if not isinstance(asset, LookupAsset):
            raise TypeError("lookup assets require LookupAsset declarations")
        if asset.tensors:
            payload: dict[str, torch.Tensor] = {}
            for key, entry in asset.tensors.items():
                payload[key] = _build_lookup_tensor(
                    resolver,
                    source=str(entry["source"]),
                    shape=tuple(int(dim) for dim in entry["shape"]),
                    dtype_name=str(entry.get("dtype", asset.dtype)),
                    scale=entry.get("scale", asset.scale),
                    prepend_zeros=bool(entry.get("prepend_zeros", False)),
                )
            save_file(payload, str(root / name))
        else:
            values = _build_lookup_tensor(
                resolver,
                source=asset.source,
                shape=asset.shape,
                dtype_name=asset.dtype,
                scale=asset.scale,
                prepend_zeros=asset.prepend_zeros,
            )
            save_file({asset.target_key: values}, str(root / name))
        written[name] = name
    return written


def add_sdk_package(bundle: CraftBundle, package, name: str, components: dict[str, dict]) -> None:
    """Use paths returned by the SDK; publishing and disk validation belong to build."""
    root = Path(bundle.directory).resolve()
    if name in bundle.weight_packages:
        raise ValueError(f"duplicate shared weight package: {name}")
    bundle.weight_packages[name] = CraftWeightPackage(
        package.index.relative_to(root).as_posix(),
        package.weights.relative_to(root).as_posix(),
    )
    for component, graphs in components.items():
        if component in bundle.components:
            raise ValueError(f"duplicate logical component: {component}")
        bundle.components[component] = CraftComponent(
            graphs={
                key: CraftGraph(
                    package.graph_path(graph).relative_to(root).as_posix(),
                    (package.directory / "ports" / f"{graph}.json").relative_to(root).as_posix(),
                )
                for key, graph in graphs.items()
            },
            weight_package=name,
        )
