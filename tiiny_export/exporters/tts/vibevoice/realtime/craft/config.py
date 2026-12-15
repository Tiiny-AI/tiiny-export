"""SDK-free configuration parser for VibeVoice-Realtime Craft export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tiiny_export.exporters.tts.vibevoice.craft.config import (
    VibeVoiceCodecConfig,
    VibeVoiceDiffusionConfig,
    VibeVoiceLanguageConfig,
)


@dataclass(frozen=True)
class VibeVoiceRealtimeCraftConfig:
    """Structural configuration parsed from VibeVoice-Realtime-0.5B config.json."""

    text_language: VibeVoiceLanguageConfig
    tts_language: VibeVoiceLanguageConfig
    diffusion: VibeVoiceDiffusionConfig
    acoustic_decoder: VibeVoiceCodecConfig
    acoustic_vae_dim: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VibeVoiceRealtimeCraftConfig:
        decoder_cfg = raw["decoder_config"]
        total_layers = int(decoder_cfg["num_hidden_layers"])
        tts_layers = int(raw["tts_backbone_num_hidden_layers"])
        text_layers = total_layers - tts_layers
        if tts_layers <= 0 or text_layers <= 0:
            raise ValueError(
                f"Invalid split layer counts: total={total_layers}, tts_backbone_num_hidden_layers={tts_layers}"
            )
        acoustic_raw = raw["acoustic_tokenizer_config"]
        return cls(
            text_language=VibeVoiceLanguageConfig.from_dict(decoder_cfg, num_hidden_layers=text_layers),
            tts_language=VibeVoiceLanguageConfig.from_dict(decoder_cfg, num_hidden_layers=tts_layers),
            diffusion=VibeVoiceDiffusionConfig.from_model_dict(raw),
            acoustic_decoder=VibeVoiceCodecConfig.from_dict(acoustic_raw, is_decoder=True),
            acoustic_vae_dim=int(acoustic_raw.get("vae_dim", raw.get("acoustic_vae_dim", 64))),
        )

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> VibeVoiceRealtimeCraftConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)
