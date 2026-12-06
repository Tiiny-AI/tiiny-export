"""Diffusers subfolder checkpoint resolution for SD3.5 Craft exports."""

from __future__ import annotations

import json
from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


_SUBFOLDERS = {
    "clip_l": "text_encoder",
    "clip_g": "text_encoder_2",
    "t5": "text_encoder_3",
    "transformer": "transformer",
    "vae": "vae",
}

_INDEX_CANDIDATES = (
    "model.safetensors.index.json",
    "diffusion_pytorch_model.safetensors.index.json",
)

_SINGLE_FILE_CANDIDATES = (
    "model.safetensors",
    "diffusion_pytorch_model.safetensors",
)


class SD35WeightResolver(CraftWeightResolver):
    """Resolve SD3.5 component tensors from their diffusers subfolders."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        component: str,
        cache_size: int = 0,
        cache_dir: str | Path | None = None,
    ) -> None:
        if component not in _SUBFOLDERS:
            raise ValueError(f"unsupported SD3.5 component {component!r}")
        self._subfolder = _SUBFOLDERS[component]
        super().__init__(model_dir, registry, cache_size=cache_size, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        root = self.model_dir / self._subfolder
        for name in _INDEX_CANDIDATES:
            index_path = root / name
            if index_path.is_file():
                weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
                return {key: f"{self._subfolder}/{filename}" for key, filename in weight_map.items()}
        for name in _SINGLE_FILE_CANDIDATES:
            single = root / name
            if single.is_file():
                return {"__default__": f"{self._subfolder}/{name}"}
        candidates = sorted(
            f.name for f in root.glob("*.safetensors") if ".fp16" not in f.name
        ) or sorted(f.name for f in root.glob("*.safetensors"))
        if len(candidates) == 1:
            return {"__default__": f"{self._subfolder}/{candidates[0]}"}
        return {}

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        relative = self._index.get(name) or self._index.get("__default__")
        if relative is not None:
            return self.model_dir / relative, name
        return self.model_dir / self._subfolder / "model.safetensors", name
