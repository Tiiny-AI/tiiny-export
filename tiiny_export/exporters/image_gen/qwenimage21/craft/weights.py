"""Raw component checkpoint storage; logical construction stays beside each module."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


class QwenImageWeightResolver(CraftWeightResolver):
    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        checkpoint_dirs: tuple[str, ...] = ("text_encoder", "transformer", "vae"),
        cache_size: int = 0,
        cache_dir: str | Path | None = None,
    ) -> None:
        # Must be set before super().__init__ because CraftWeightResolver.__init__ calls _load_index().
        self._checkpoint_dirs = checkpoint_dirs
        super().__init__(model_dir, registry, cache_size=cache_size, cache_dir=cache_dir)

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        return self.model_dir / self._index[name], name.split(".", 1)[1]

    def _load_index(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for component in self._checkpoint_dirs:
            directory = self.model_dir / component
            index = next(directory.glob("*.safetensors.index.json"), None)
            if index is not None:
                entries = json.loads(index.read_text())["weight_map"]
                result.update({f"{component}.{key}": f"{component}/{file}" for key, file in entries.items()})
            else:
                for file in directory.glob("*.safetensors"):
                    with safe_open(str(file), framework="np") as checkpoint:
                        result.update(
                            {f"{component}.{key}": str(file.relative_to(self.model_dir)) for key in checkpoint.keys()}
                        )
        return result

    @classmethod
    def from_component(
        cls,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        checkpoint_dirs: tuple[str, ...] = ("text_encoder", "transformer", "vae"),
        cache_dir: str | Path | None = None,
    ) -> QwenImageWeightResolver:
        return cls(Path(model_dir), registry, checkpoint_dirs=checkpoint_dirs, cache_size=0, cache_dir=cache_dir)
