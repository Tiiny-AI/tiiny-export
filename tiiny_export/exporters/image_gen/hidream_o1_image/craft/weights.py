"""Checkpoint weight resolver for HiDream-O1-Image Dev Craft graphs."""

from __future__ import annotations

from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft import CraftWeightResolver


class HiDreamWeightResolver(CraftWeightResolver):
    """Resolve HiDream-O1-Image Dev tensors from the root HF checkpoint."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__(Path(model_dir), registry, cache_size=0, cache_dir=cache_dir)
