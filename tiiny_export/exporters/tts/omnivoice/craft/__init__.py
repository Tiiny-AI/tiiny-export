"""Native Craft backend for OmniVoice TTS."""

from __future__ import annotations

from .specs import ALL_OMNIVOICE_COMPONENTS, build_component_specs, build_groups, quantization_options


__all__ = [
    "ALL_OMNIVOICE_COMPONENTS",
    "build_component_specs",
    "build_groups",
    "quantization_options",
]
