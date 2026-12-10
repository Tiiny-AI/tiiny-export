"""Component checkpoint storage for Anima; supports cross-subfolder text_encoder + llm_adapter loading."""

from __future__ import annotations

from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver, index_safetensors_dir


_DEFAULT_CHECKPOINT_DIRS: dict[str, tuple[str, ...]] = {
    "text_encoder": ("text_encoder", "transformer"),
    "transformer": ("transformer",),
    "vae": ("vae",),
}

_DEFAULT_SAFETENSORS_FILE: dict[str, str] = {
    "text_encoder": "model.safetensors",
    "transformer": "diffusion_pytorch_model.safetensors",
    "vae": "diffusion_pytorch_model.safetensors",
}


class AnimaWeightResolver(CraftWeightResolver):
    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        component: str,
        checkpoint_dirs: tuple[str, ...] | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        if component not in _DEFAULT_CHECKPOINT_DIRS:
            raise ValueError(f"unknown Anima component: {component!r}")
        self.component = component
        # Must be set before super().__init__ because CraftWeightResolver.__init__ calls _load_index().
        self._checkpoint_dirs = _DEFAULT_CHECKPOINT_DIRS[component] if checkpoint_dirs is None else checkpoint_dirs
        super().__init__(Path(model_dir), registry, cache_size=0, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        index: dict[str, str] = {}
        for subdir in self._checkpoint_dirs:
            default_file = _DEFAULT_SAFETENSORS_FILE.get(subdir)
            if default_file is None:
                raise ValueError(f"unknown Anima checkpoint dir: {subdir!r}")
            entries = index_safetensors_dir(self.model_dir, subdir, default_file)
            if subdir == "transformer" and self.component == "text_encoder":
                for key, shard in entries.items():
                    if key.startswith("llm_adapter."):
                        index[key] = shard
            else:
                index.update(entries)
        return index
