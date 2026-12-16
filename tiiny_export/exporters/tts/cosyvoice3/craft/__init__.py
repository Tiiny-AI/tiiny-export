"""Native Craft exporter modules for Fun-CosyVoice3 RL."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .config import (
    CosyVoice3CraftConfig,
    CosyVoice3FlowCraftConfig,
    CosyVoice3HiFTCraftConfig,
    CosyVoice3LanguageCraftConfig,
    euler_schedule,
)
from .specs import (
    ALL_COSYVOICE3_CRAFT_COMPONENTS,
    build_component_specs,
    build_groups,
    component_bucket_specs,
    export_runtime_assets,
    quantization_options,
)


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CosyVoice3CraftPipeline": (".export", "CosyVoice3CraftPipeline"),
    "export_craft_bundle": (".export", "export_craft_bundle"),
    "define_cosyvoice3_language": (".language", "define_cosyvoice3_language"),
    "define_cosyvoice3_flow": (".flow", "define_cosyvoice3_flow"),
    "build_cosyvoice3_hift": (".hift", "build_cosyvoice3_hift"),
}

__all__ = [
    "ALL_COSYVOICE3_CRAFT_COMPONENTS",
    "CosyVoice3CraftConfig",
    "CosyVoice3CraftPipeline",
    "CosyVoice3FlowCraftConfig",
    "CosyVoice3HiFTCraftConfig",
    "CosyVoice3LanguageCraftConfig",
    "build_component_specs",
    "build_cosyvoice3_hift",
    "build_groups",
    "component_bucket_specs",
    "define_cosyvoice3_flow",
    "define_cosyvoice3_language",
    "euler_schedule",
    "export_craft_bundle",
    "export_runtime_assets",
    "quantization_options",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = import_module(module_name, package=__name__)
    return getattr(module, attr_name)
