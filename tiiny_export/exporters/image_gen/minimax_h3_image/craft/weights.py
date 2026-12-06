"""Component checkpoint storage for MiniMax H3 Image; keeps model_dir at checkpoint root."""

from __future__ import annotations

from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver, index_safetensors_dir

from ..specs import DIT_COMPONENTS, TEXT_COMPONENTS


class MiniMaxH3ImageWeightResolver(CraftWeightResolver):
    """Resolve MiniMax H3 Image checkpoints from text_encoder/, transformer/, and vae/."""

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
        if self.component == "vision_encoder":
            return index_safetensors_dir(self.model_dir, "text_encoder", "model.safetensors")
        if self.component in TEXT_COMPONENTS:
            # Merged text conditioner reads Qwen3-VL layers from text_encoder/ and
            # context_embedder + token_refiner from transformer/.
            index = index_safetensors_dir(self.model_dir, "text_encoder", "model.safetensors")
            tr_index = index_safetensors_dir(self.model_dir, "transformer", "diffusion_pytorch_model.safetensors")
            for key, shard in tr_index.items():
                if key.startswith(("context_embedder.", "token_refiner.")):
                    index[key] = shard
            return index
        if self.component in ("image_projection", "transformer", *DIT_COMPONENTS):
            return index_safetensors_dir(self.model_dir, "transformer", "diffusion_pytorch_model.safetensors")
        if self.component in ("vae_encode", "vae_decode", "vae"):
            return index_safetensors_dir(self.model_dir, "vae", "diffusion_pytorch_model.safetensors")
        raise ValueError(f"unknown MiniMax H3 Image component: {self.component!r}")

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        relative = self._index.get(name)
        if relative is not None:
            return self.model_dir / relative, name
        if self.component == "vision_encoder":
            return self.model_dir / "text_encoder" / "model.safetensors", name
        if self.component in TEXT_COMPONENTS:
            if name.startswith(("context_embedder.", "token_refiner.")):
                return self.model_dir / "transformer" / "diffusion_pytorch_model.safetensors", name
            return self.model_dir / "text_encoder" / "model.safetensors", name
        if self.component in ("image_projection", "transformer", *DIT_COMPONENTS):
            return self.model_dir / "transformer" / "diffusion_pytorch_model.safetensors", name
        return self.model_dir / "vae" / "diffusion_pytorch_model.safetensors", name
