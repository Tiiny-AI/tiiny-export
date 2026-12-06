"""Component checkpoint storage; tensor construction belongs to CheckpointBinding."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


class ZImageWeightResolver(CraftWeightResolver):
    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        component: str,
        head_dim: int = 128,
        cache_dir: str | Path | None = None,
    ) -> None:
        del head_dim
        self.component = component
        self._default_file = (
            "model.safetensors" if component == "text_encoder" else "diffusion_pytorch_model.safetensors"
        )
        super().__init__(Path(model_dir), registry, cache_size=0, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        subdir = self.model_dir / self.component
        for name in ("model.safetensors.index.json", "diffusion_pytorch_model.safetensors.index.json"):
            path = subdir / name
            if path.is_file():
                weight_map = json.loads(path.read_text(encoding="utf-8"))["weight_map"]
                return {key: f"{self.component}/{shard}" for key, shard in weight_map.items()}
        path = subdir / self._default_file
        if not path.is_file():
            return {}
        with safe_open(str(path), framework="np") as checkpoint:
            return dict.fromkeys(checkpoint.keys(), f"{self.component}/{self._default_file}")

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        relative = self._index.get(name) or f"{self.component}/{self._default_file}"
        return self.model_dir / relative, name
