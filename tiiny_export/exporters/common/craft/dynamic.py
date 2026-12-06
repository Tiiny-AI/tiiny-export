"""SDK-free helpers for dynamic-capacity Craft buckets and config_builder port detection."""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from tiiny_export.exporters.common.component_spec import ArtifactRegistry, CraftBundle


def preferred_static_attention_config(
    heads: int,
    head_dim: int,
    *,
    capacity: int | None = None,
    mask_2d: bool = False,
) -> tuple[tuple[int, int], int | None]:
    """Select dense ``StaticAttentionStage`` ``(tiles, head_tile)`` for dual-core XH2 HMFP8 attention.

    Real XH2 ASIC measurements (ERNIE-Image-Turbo int8) show ``tiles=(512, 512), head_tile=4``
    beats monolithic static across all resolutions (-2.3% at 512x512, -22.1% at 1024x1024,
    -11.4% at 1536x960) with half the binary size of ``(384, 1024)`` (6.66 MB vs 14.46 MB).
    Requires 1D broadcast mask ``(1, 1, 1, K)``, ``local_heads >= 4`` (``heads >= 8`` on
    dual-core), and ``head_dim % 32 == 0``.
    Per-query masks ``(1, 1, Q, K)`` use ``tiles=(512, 1024)`` with no explicit head grouping.
    """
    if mask_2d:
        return (512, 1024), None
    if heads >= 8 and 0 < head_dim <= 128 and head_dim % 32 == 0:
        if capacity is not None and capacity % 512 != 0 and capacity % 384 == 0:
            return (384, 1024), 4
        return (512, 512), 4
    if heads >= 4 and heads % 4 == 0 and head_dim == 128:
        return (512, 1024), 2
    return (512, 1024), None


def ceil_multiple(value: int, multiple: int) -> int:
    """Round a positive integer up to the nearest positive multiple of ``multiple``."""
    if type(value) is not int or value <= 0:
        raise ValueError("value must be a positive integer")
    if type(multiple) is not int or multiple <= 0:
        raise ValueError("multiple must be a positive integer")
    return ((value + multiple - 1) // multiple) * multiple


def has_dynamic_tokens_port(
    registry: ArtifactRegistry,
    component: str,
    key: Any,
    root: Path,
    *,
    port_name: str = "active_tokens",
) -> bool:
    """Return True iff recorded Craft port metadata exposes ``port_name: int32[1]``."""
    path = registry.get_craft_port(component, key)
    if path is None:
        return False
    port_file = Path(path) if Path(path).is_absolute() else root / path
    if not port_file.is_file():
        return False
    ports = dict(json.loads(port_file.read_text(encoding="utf-8")).get("graph_inputs", ()))
    port = ports.get(port_name)
    return (
        isinstance(port, dict)
        and port.get("shape") == [1]
        and port.get("dtype") == "int32"
        and port.get("packing") is None
    )


def dynamic_component_keys(
    registry: ArtifactRegistry,
    component: str,
    root: Path,
    *,
    port_name: str = "active_tokens",
) -> tuple[Any, ...] | None:
    """Return recorded bucket keys when all buckets of ``component`` are dynamic, else ``None``.

    Raises ``RuntimeError`` when a component mixes fixed and dynamic buckets.
    """
    keys = tuple(registry.get_hmm_map(component).keys())
    if not keys:
        return None
    flags = [has_dynamic_tokens_port(registry, component, key, root, port_name=port_name) for key in keys]
    if any(flags) and not all(flags):
        raise RuntimeError(f"Mixed fixed/dynamic buckets for {component}; re-export the component group")
    return keys if all(flags) else None


def load_graph_inputs(
    registry: ArtifactRegistry,
    component: str,
    key: Any,
    root: Path,
) -> dict[str, dict[str, Any]] | None:
    """Return ``graph_inputs`` from the recorded Craft ``ports.json``, or ``None`` if absent."""
    path = registry.get_craft_port(component, key)
    if path is None:
        return None
    port_file = Path(path) if Path(path).is_absolute() else root / path
    if not port_file.is_file():
        return None
    return dict(json.loads(port_file.read_text(encoding="utf-8")).get("graph_inputs", ()))


def inspect_kv_cache_precision(
    registry: ArtifactRegistry,
    components: Sequence[str],
    keys: Sequence[Any],
    root: Path,
) -> str:
    """Inspect ``key_cache``/``value_cache`` ports across stages and return ``'hmfp8'`` or ``'float16'``."""
    precisions: set[str] = set()
    for component in components:
        for key in keys:
            ports = load_graph_inputs(registry, component, key, root)
            if ports is None:
                raise RuntimeError(f"Missing Craft port metadata for {component}[{key}]")
            for name, axis in (("key_cache", 3), ("value_cache", 2)):
                spec = ports.get(name)
                if not isinstance(spec, dict):
                    raise ValueError(f"Missing cache port {component}.{name}")
                if spec.get("dtype") == "int8" and spec.get("packing") == {"axis": axis}:
                    precisions.add("hmfp8")
                elif spec.get("dtype") == "float16" and spec.get("packing") is None:
                    precisions.add("float16")
                else:
                    raise ValueError(f"Unsupported cache storage for {component}.{name}")
    if len(precisions) != 1:
        raise ValueError("All cache-sharing parts must use the same KVCache precision")
    return precisions.pop()


def relpath_or_same(path: str, output_dir: str | Path | None) -> str:
    """Convert an absolute path to be relative to ``output_dir`` when ``output_dir`` is given."""
    if output_dir and path and os.path.isabs(path):
        return os.path.relpath(path, output_dir)
    return path


def required_hmm(
    registry: ArtifactRegistry,
    component: str,
    key: Any = "__default__",
    output_dir: str | Path | None = None,
) -> str:
    """Fetch a required HMM path from ``registry`` and return it relative to ``output_dir``."""
    path = registry.get_hmm(component, key)
    if not path:
        raise RuntimeError(f"Missing required HMM artifact for {component}[{key}]")
    return relpath_or_same(path, output_dir)


def make_craft_bundle_exporter(
    module_path: str,
    attr: str = "export_craft_bundle",
) -> Callable[..., CraftBundle]:
    """Return a lazy SDK-free ``CraftBuildGroup.export_fn`` delegating to ``module_path.attr``."""

    def _export_bundle(
        *,
        model_dir: str,
        model_name: str,
        output_dir: str,
        cache_dir: str,
        debug_dir: str | None = None,
        **params: Any,
    ) -> CraftBundle:
        fn = getattr(importlib.import_module(module_path), attr)
        return fn(
            model_dir=model_dir,
            model_name=model_name,
            output_dir=output_dir,
            cache_dir=cache_dir,
            debug_dir=debug_dir,
            **params,
        )

    return _export_bundle
