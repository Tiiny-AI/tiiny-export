"""PyTorch model.pt weight resolver for Fun-ASR-Nano Craft export."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np
import torch

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


class FunASRNanoWeightResolver(CraftWeightResolver):
    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        self._pt_path = Path(model_dir).resolve() / "model.pt"
        if not self._pt_path.is_file():
            raise FileNotFoundError(f"Fun-ASR-Nano checkpoint not found: {self._pt_path}")
        self._lock = threading.Lock()
        self._state: dict[str, torch.Tensor] | None = None
        stat = self._pt_path.stat()
        self._stamp = f"{self._pt_path.name}:{stat.st_size}:{stat.st_mtime_ns}"
        super().__init__(model_dir, registry, cache_size=cache_size, cache_dir=cache_dir)

    def _load_state(self) -> dict[str, torch.Tensor]:
        with self._lock:
            if self._state is None:
                loaded = torch.load(str(self._pt_path), map_location="cpu", weights_only=True)
                if isinstance(loaded, dict) and "state_dict" in loaded:
                    loaded = loaded["state_dict"]
                self._state = loaded
            return self._state

    def source_tensor_meta(self, name: str) -> tuple[str | None, str, list[int], str] | None:
        del name
        return None

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        del cache
        state = self._load_state()
        if name not in state:
            raise FileNotFoundError(f"tensor {name!r} not found in {self._pt_path}")
        arr = state[name].detach().cpu()
        if arr.dtype == torch.bfloat16:
            arr = arr.float()
        return np.ascontiguousarray(arr.numpy())

    def source_fingerprint(self, name: str) -> str:
        t = self._load_state()[name]
        return hashlib.sha256(f"{self._stamp}:{name}:{list(t.shape)}:{t.dtype}".encode()).hexdigest()
