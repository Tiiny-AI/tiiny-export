"""Component checkpoint storage for MiniMax H3 Image; keeps model_dir at checkpoint root."""

from __future__ import annotations

from pathlib import Path

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver, index_safetensors_dir

from ..specs import resolve_component_subdir


_VALID_CHECKPOINT_DIRS = frozenset({"text_encoder", "transformer", "vae"})


class MiniMaxH3ImageWeightResolver(CraftWeightResolver):
    """Resolve MiniMax H3 Image checkpoints from text_encoder/, transformer/, and vae/."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        checkpoint_dirs: tuple[str, ...] = ("text_encoder", "transformer", "vae"),
        cache_size: int = 0,
        cache_dir: str | Path | None = None,
    ) -> None:
        if not checkpoint_dirs or not set(checkpoint_dirs).issubset(_VALID_CHECKPOINT_DIRS):
            raise ValueError(f"unknown MiniMax H3 Image checkpoint_dirs: {checkpoint_dirs!r}")
        # Must be set before super().__init__ because CraftWeightResolver.__init__ calls _load_index().
        self._checkpoint_dirs = checkpoint_dirs
        self._transformer_dir = resolve_component_subdir(model_dir, "transformer")
        self._vae_dir = resolve_component_subdir(model_dir, "vae")
        super().__init__(Path(model_dir), registry, cache_size=cache_size, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        index: dict[str, str] = {}
        if "text_encoder" in self._checkpoint_dirs:
            index.update(index_safetensors_dir(self.model_dir, "text_encoder", "model.safetensors"))
        if "transformer" in self._checkpoint_dirs:
            tr_index = index_safetensors_dir(
                self.model_dir, self._transformer_dir, "diffusion_pytorch_model.safetensors"
            )
            if "text_encoder" in self._checkpoint_dirs:
                # Merged text conditioner reads context_embedder + token_refiner from transformer/.
                for key, shard in tr_index.items():
                    if key.startswith(("context_embedder.", "token_refiner.")):
                        index[key] = shard
            else:
                index.update(tr_index)
        if "vae" in self._checkpoint_dirs:
            index.update(index_safetensors_dir(self.model_dir, self._vae_dir, "diffusion_pytorch_model.safetensors"))
        return index

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        relative = self._index.get(name)
        if relative is not None:
            return self.model_dir / relative, name
        if "text_encoder" in self._checkpoint_dirs and not (
            "transformer" in self._checkpoint_dirs and name.startswith(("context_embedder.", "token_refiner."))
        ):
            return self.model_dir / "text_encoder" / "model.safetensors", name
        if "transformer" in self._checkpoint_dirs:
            return self.model_dir / self._transformer_dir / "diffusion_pytorch_model.safetensors", name
        return self.model_dir / self._vae_dir / "diffusion_pytorch_model.safetensors", name

    @classmethod
    def from_component(
        cls,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        checkpoint_dirs: tuple[str, ...] = ("text_encoder", "transformer", "vae"),
        cache_dir: str | Path | None = None,
    ) -> MiniMaxH3ImageWeightResolver:
        return cls(Path(model_dir), registry, checkpoint_dirs=checkpoint_dirs, cache_size=0, cache_dir=cache_dir)
