"""Native Craft graphs and export pipeline for Unlimited-OCR."""

from __future__ import annotations

from importlib import import_module


_EXPORT_ATTRS = {
    "UnlimitedOCRCraftPipeline": ".export",
    "UnlimitedOCRPrecision": ".text_encoder",
    "UnlimitedOCRTextConfig": ".text_encoder",
    "UnlimitedOCRTextGraph": ".text_encoder",
    "UnlimitedOCRTextModel": ".text_encoder",
    "export_craft_bundle": ".export",
}

__all__ = list(_EXPORT_ATTRS)


def __getattr__(name: str):
    module_name = _EXPORT_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(name)
    return getattr(import_module(module_name, __name__), name)
