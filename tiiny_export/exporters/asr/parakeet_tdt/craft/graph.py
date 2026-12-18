"""Unified native Craft graph dispatcher for Parakeet-TDT-0.6B-v3."""

from __future__ import annotations

from tiiny_export.exporters.common.craft import CraftGraphSpec

from .decoder_joint import build_parakeet_decoder_joint_spec
from .encoder import build_parakeet_encoder_spec


def build_parakeet_tdt_graph(
    *,
    model_name: str,
    component: str,
    mel_width: int | None = None,
    bits: int = 8,
    act_bits: int = 8,
) -> CraftGraphSpec:
    if component == "encoder":
        if mel_width is None:
            raise ValueError("mel_width is required for parakeet encoder")
        return build_parakeet_encoder_spec(
            mel_width=int(mel_width),
            graph_name=f"{model_name}_encoder_{int(mel_width)}",
            bits=bits,
            act_bits=act_bits,
        )
    if component == "decoder_joint":
        return build_parakeet_decoder_joint_spec(
            graph_name=f"{model_name}_decoder_joint",
            bits=bits,
            act_bits=act_bits,
        )
    raise KeyError(f"Unknown Parakeet-TDT Craft component: {component}")
