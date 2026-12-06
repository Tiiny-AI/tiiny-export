"""Component checkpoint storage for FLUX 3 Image Klein; keeps model_dir at checkpoint root."""

from __future__ import annotations

from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import (
    CraftWeightResolver,
    index_safetensors_dir,
    index_safetensors_file,
)


class Flux3WeightResolver(CraftWeightResolver):
    """Resolve FLUX 3 checkpoints from text_encoder/, model.safetensors, and ae.safetensors."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        component: str,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.component = component
        super().__init__(Path(model_dir), registry, cache_size=0, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        if self.component == "text_encoder":
            index = index_safetensors_dir(self.model_dir, "text_encoder", "model.safetensors")
            root_model = self.model_dir / "model.safetensors"
            if root_model.is_file():
                index["txt_in.weight"] = "model.safetensors"
            return index
        if self.component == "transformer" or self.component.startswith("transformer_"):
            return index_safetensors_file(self.model_dir, "model.safetensors")
        if self.component in ("vae_decoder", "vae_encoder", "vae"):
            return index_safetensors_file(self.model_dir, "ae.safetensors")
        raise ValueError(f"unknown FLUX 3 component: {self.component!r}")

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        relative = self._index.get(name)
        if relative is not None:
            return self.model_dir / relative, name
        if self.component in ("vae_decoder", "vae_encoder", "vae"):
            return self.model_dir / "ae.safetensors", name
        if self.component == "text_encoder" and name != "txt_in.weight":
            return self.model_dir / "text_encoder" / "model.safetensors", name
        return self.model_dir / "model.safetensors", name

    def source_component(self, name: str, rel_path: str | None) -> str | None:
        if rel_path is None:
            path, _ = self._checkpoint_location(name)
            try:
                rel_path = path.resolve().relative_to(self.model_dir.resolve()).as_posix()
            except ValueError:
                rel_path = path.name
        if rel_path == "model.safetensors":
            return "transformer"
        if rel_path == "ae.safetensors":
            return "vae"
        if "/" in rel_path:
            return rel_path.split("/", 1)[0]
        return None
