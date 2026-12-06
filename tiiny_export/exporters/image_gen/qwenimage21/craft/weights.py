"""Raw component checkpoint storage; logical construction stays beside each module."""

import json
from pathlib import Path

from safetensors import safe_open

from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


class QwenImageWeightResolver(CraftWeightResolver):
    def _checkpoint_location(self, name):
        return self.model_dir / self._index[name], name.split(".", 1)[1]

    def _load_index(self):
        result = {}
        for component in ("text_encoder", "transformer", "vae"):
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
    def from_component(cls, model_dir, registry, *, cache_dir=None):
        return cls(Path(model_dir), registry, cache_size=0, cache_dir=cache_dir)
