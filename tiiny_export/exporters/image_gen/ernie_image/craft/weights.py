"""Component checkpoint storage for ERNIE Image; tensor construction belongs to CheckpointBinding."""

from __future__ import annotations

from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver, index_safetensors_dir


class ErnieImageWeightResolver(CraftWeightResolver):
    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        component: str,
        cache_dir: str | Path | None = None,
    ) -> None:
        # Must be set before super().__init__ because CraftWeightResolver.__init__ calls _load_index().
        self.component = component
        self._default_file = (
            "model.safetensors" if component == "text_encoder" else "diffusion_pytorch_model.safetensors"
        )
        super().__init__(Path(model_dir), registry, cache_size=0, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        return index_safetensors_dir(self.model_dir, self.component, self._default_file)

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        relative = self._index.get(name) or f"{self.component}/{self._default_file}"
        return self.model_dir / relative, name
