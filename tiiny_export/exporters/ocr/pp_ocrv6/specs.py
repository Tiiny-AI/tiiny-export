"""Export specifications for PP-OCRv6."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PPOCRv6RecExporterConfig:
    model_dir: str
    widths: tuple[int, ...]
    height: int
    batch_size: int
    num_layers: int


MODELS: dict[str, PPOCRv6RecExporterConfig] = {
    "pp_ocrv6_medium_rec": PPOCRv6RecExporterConfig(
        model_dir="PP-OCRv6_medium_rec",
        widths=(320, 480, 640, 720, 960, 1280, 1600, 1920, 2560, 3200),
        height=48,
        batch_size=1,
        num_layers=0,
    ),
}
