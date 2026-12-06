"""Component checkpoint storage for Anima; supports cross-subfolder text_encoder + llm_adapter loading."""

from __future__ import annotations

from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver, index_safetensors_dir


class AnimaWeightResolver(CraftWeightResolver):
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
            transformer_index = index_safetensors_dir(
                self.model_dir, "transformer", "diffusion_pytorch_model.safetensors"
            )
            for key, shard in transformer_index.items():
                if key.startswith("llm_adapter."):
                    index[key] = shard
            return index
        if self.component == "transformer":
            return index_safetensors_dir(self.model_dir, "transformer", "diffusion_pytorch_model.safetensors")
        if self.component == "vae":
            return index_safetensors_dir(self.model_dir, "vae", "diffusion_pytorch_model.safetensors")
        raise ValueError(f"unknown Anima component: {self.component!r}")
