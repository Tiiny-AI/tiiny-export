"""Native Craft modules for Unlimited-SVG (lazy imports so spec helpers remain SDK-free)."""

from __future__ import annotations

import importlib
from typing import Any


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "UnlimitedSVGCLIPConfig": (".clip_projector", "UnlimitedSVGCLIPConfig"),
    "UnlimitedSVGCLIPGraph": (".clip_projector", "UnlimitedSVGCLIPGraph"),
    "UnlimitedSVGCLIPModel": (".clip_projector", "UnlimitedSVGCLIPModel"),
    "UnlimitedSVGCraftPipeline": (".export", "UnlimitedSVGCraftPipeline"),
    "UnlimitedSVGPrecision": (".text_encoder", "UnlimitedSVGPrecision"),
    "UnlimitedSVGSAMConfig": (".sam_encoder", "UnlimitedSVGSAMConfig"),
    "UnlimitedSVGSAMGraph": (".sam_encoder", "UnlimitedSVGSAMGraph"),
    "UnlimitedSVGSAMModel": (".sam_encoder", "UnlimitedSVGSAMModel"),
    "UnlimitedSVGTextConfig": (".text_encoder", "UnlimitedSVGTextConfig"),
    "UnlimitedSVGTextGraph": (".text_encoder", "UnlimitedSVGTextGraph"),
    "UnlimitedSVGTextModel": (".text_encoder", "UnlimitedSVGTextModel"),
    "UnlimitedSVGWeightResolver": (".weights", "UnlimitedSVGWeightResolver"),
    "export_craft_bundle": (".export", "export_craft_bundle"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
