"""Materialize SDK bundles and row lookup assets without runtime package orchestration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import save_file

from ..component_spec import CraftBundle, CraftComponent, CraftGraph, CraftWeightPackage


@dataclass(frozen=True)
class LookupAsset:
    """A checkpoint table indexed by the runtime, with an optional export-time scale."""

    source: str
    shape: tuple[int, ...]
    scale: float | None = None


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
        values = torch.from_numpy(resolver.read_checkpoint(asset.source).copy()).to(torch.float16).contiguous()
        if tuple(values.shape) != tuple(asset.shape) or not torch.isfinite(values).all():
            raise ValueError(f"{asset.source}: embedding must be finite and match {asset.shape}")
        if asset.scale is not None:
            if not math.isfinite(asset.scale) or asset.scale <= 0:
                raise ValueError("embedding_scale must be finite and positive")
            values = (values * torch.tensor(asset.scale, dtype=torch.float16)).contiguous()
            if not torch.isfinite(values).all():
                raise ValueError("scaled embedding is not finite")
        save_file({"weight": values}, str(root / name))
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
