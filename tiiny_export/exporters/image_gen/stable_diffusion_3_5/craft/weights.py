"""Diffusers subfolder checkpoint resolution for SD3.5 Craft exports."""

from __future__ import annotations

from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver, index_safetensors_dir


_SUBFOLDERS = {
    "clip_l": "text_encoder",
    "clip_g": "text_encoder_2",
    "t5": "text_encoder_3",
    "transformer": "transformer",
    "vae": "vae",
}

_DEFAULT_FILES = {
    "clip_l": "model.safetensors",
    "clip_g": "model.safetensors",
    "t5": "model.safetensors",
    "transformer": "diffusion_pytorch_model.safetensors",
    "vae": "diffusion_pytorch_model.safetensors",
}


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
        self._default_file = _DEFAULT_FILES[component]
        # Must be set before super().__init__ because CraftWeightResolver.__init__ calls _load_index().
        self._checkpoint_dirs = (self._subfolder,)
        super().__init__(model_dir, registry, cache_size=cache_size, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for subdir in self._checkpoint_dirs:
            index = index_safetensors_dir(self.model_dir, subdir, self._default_file)
            if index:
                result.update(index)
                continue
            root = self.model_dir / subdir
            candidates = sorted(
                f.name for f in root.glob("*.safetensors") if ".fp16" not in f.name
            ) or sorted(f.name for f in root.glob("*.safetensors"))
            if len(candidates) == 1:
                result["__default__"] = f"{subdir}/{candidates[0]}"
        return result

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        relative = self._index.get(name) or self._index.get("__default__")
        if relative is not None:
            return self.model_dir / relative, name
        return self.model_dir / self._subfolder / self._default_file, name
