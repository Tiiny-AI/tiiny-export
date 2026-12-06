"""Native Craft graphs and export pipeline for PP-OCRv6 text recognition."""

from __future__ import annotations

from importlib import import_module


_EXPORT_ATTRS = {
    "PPOCRv6BackboneConfig": ".text_recognition",
    "PPOCRv6CraftPipeline": ".export",
    "PPOCRv6RecConfig": ".text_recognition",
    "PPOCRv6RecGraph": ".text_recognition",
    "PPOCRv6RecModel": ".text_recognition",
    "PPOCRv6WeightResolver": ".weights",
    "export_craft_bundle": ".export",
    "fold_conv_bn": ".weights",
    "fold_pp_ocrv6_state_dict": ".weights",
}

__all__ = list(_EXPORT_ATTRS)


def __getattr__(name: str):
    module_name = _EXPORT_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(name)
    return getattr(import_module(module_name, __name__), name)
