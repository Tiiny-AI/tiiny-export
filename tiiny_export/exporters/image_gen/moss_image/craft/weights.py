"""Component checkpoint storage for MOSS Image; supports scoped cross-subfolder loading."""

from __future__ import annotations

from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver, index_safetensors_dir


_SAFETENSORS_NAMES: dict[str, str] = {
    "text_encoder": "model.safetensors",
    "transformer": "diffusion_pytorch_model.safetensors",
    "vae": "diffusion_pytorch_model.safetensors",
}


class MOSSImageWeightResolver(CraftWeightResolver):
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
        super().__init__(Path(model_dir), registry, cache_size=cache_size, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        index: dict[str, str] = {}
        text_encoder_only_transformer = self._checkpoint_dirs == ("text_encoder", "transformer")
        for directory in self._checkpoint_dirs:
            filename = _SAFETENSORS_NAMES.get(directory)
            if filename is None:
                raise ValueError(f"unknown MOSS Image checkpoint directory: {directory!r}")
            entries = index_safetensors_dir(self.model_dir, directory, filename)
            if directory == "transformer" and text_encoder_only_transformer:
                index.update({k: v for k, v in entries.items() if k.startswith("text_embedder.")})
            else:
                index.update(entries)
        return index
