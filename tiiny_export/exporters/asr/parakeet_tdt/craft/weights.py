"""Weight resolver and .nemo->safetensors cache converter for Parakeet-TDT-0.6B-v3 Craft."""

from __future__ import annotations

import hashlib
import shutil
import tarfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from tiiny_export.exporters.common.craft.weights import CraftWeightResolver

from ..assets import archive_identity


PARAKEET_PREFIX = "parakeet_tdt."


def ensure_safetensors_from_nemo(nemo_path: Path, out_sf_path: Path) -> Path:
    """Extract model_weights.ckpt from a .nemo tar archive and convert to safetensors.

    The result goes in a per-archive subdirectory of ``out_sf_path``'s parent, so checkpoints
    sharing one cache directory never reuse each other's conversion.
    """
    out_sf_path = out_sf_path.parent / archive_identity(nemo_path) / out_sf_path.name
    if out_sf_path.is_file():
        return out_sf_path
    out_sf_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = out_sf_path.with_suffix(".ckpt")
    if not tmp_ckpt.is_file():
        with tarfile.open(nemo_path) as tar:
            member = next(m for m in tar.getmembers() if m.name.endswith("model_weights.ckpt"))
            with tar.extractfile(member) as src, tmp_ckpt.with_suffix(".tmp").open("wb") as dst:
                shutil.copyfileobj(src, dst)
        tmp_ckpt.with_suffix(".tmp").replace(tmp_ckpt)
    ckpt = torch.load(str(tmp_ckpt), map_location="cpu", weights_only=True)
    sd = ckpt.get("state_dict", ckpt.get("model", ckpt))
    tensors = {k: v.detach().clone().contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}
    tmp_sf = out_sf_path.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp_sf))
    tmp_sf.replace(out_sf_path)
    return out_sf_path


def _pad_2d(arr: np.ndarray, out_rows: int, out_cols: int) -> np.ndarray:
    r, c = arr.shape
    if r == out_rows and c == out_cols:
        return np.ascontiguousarray(arr)
    out = np.zeros((out_rows, out_cols), dtype=arr.dtype)
    out[:r, :c] = arr
    return np.ascontiguousarray(out)


def _pad_1d(arr: np.ndarray, out_len: int) -> np.ndarray:
    n = arr.shape[0]
    if n == out_len:
        return np.ascontiguousarray(arr)
    out = np.zeros((out_len,), dtype=arr.dtype)
    out[:n] = arr
    return np.ascontiguousarray(out)


class ParakeetTDTWeightResolver(CraftWeightResolver):
    def __init__(
        self,
        model_dir: str | Path,
        registry,
        *,
        default_file: str = "model.safetensors",
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        self._default_file = default_file
        super().__init__(model_dir, registry, cache_size=cache_size, cache_dir=cache_dir)

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        return self.model_dir / (self._index.get(name) or self._default_file), name

    @classmethod
    def _is_virtual(cls, name: str) -> bool:
        return name.startswith(PARAKEET_PREFIX)

    def source_tensor_meta(self, name: str):
        if self._is_virtual(name):
            return None
        path, tensor_name = self._checkpoint_location(name)
        if not path.is_file():
            return None
        _, st_header = self._get_safetensors_header(path.resolve())
        if tensor_name not in st_header:
            return None
        return super().source_tensor_meta(name)

    def _read_tensor(self, name: str):
        if self._is_virtual(name):
            return None
        return super()._read_tensor(name)

    def _resolve_virtual(self, name: str) -> tuple[np.ndarray, str]:
        rel = name[len(PARAKEET_PREFIX) :]
        if rel.startswith("unsqueeze_uv|"):
            _, src = rel.split("|")
            arr = np.ascontiguousarray(super()._read(src, cache=False).astype(np.float32)[None, None, :, :])
            fp = hashlib.sha256(f"pk_uv:{super().source_fingerprint(src)}".encode()).hexdigest()
            return arr, fp
        if rel.startswith("pos_proj_t|"):
            _, fs, src = rel.split("|")
            frames = int(fs)
            d_model = 1024
            positions = np.arange(frames - 1, -frames, -1, dtype=np.float32)[:, None]
            div_term = np.exp(np.arange(0, d_model, 2, dtype=np.float32) * -(np.log(10000.0) / d_model))
            table = np.zeros((2 * frames - 1, d_model), dtype=np.float32)
            table[:, 0::2] = np.sin(positions * div_term)
            table[:, 1::2] = np.cos(positions * div_term)
            w = super()._read(src, cache=False).astype(np.float32)
            proj = table @ w.T
            proj = proj.reshape(1, 2 * frames - 1, 8, 128).transpose(0, 2, 3, 1)
            arr = np.ascontiguousarray(proj)
            fp = hashlib.sha256(f"pk_pos:{frames}:{super().source_fingerprint(src)}".encode()).hexdigest()
            return arr, fp
        if rel.startswith("squeeze_pw|"):
            _, src = rel.split("|")
            arr = np.ascontiguousarray(super()._read(src, cache=False).astype(np.float32).squeeze(-1))
            fp = hashlib.sha256(f"pk_pw:{super().source_fingerprint(src)}".encode()).hexdigest()
            return arr, fp
        if rel.startswith("bnfold1d_w|"):
            _, conv_key, bn_pfx = rel.split("|")
            w = super()._read(conv_key, cache=False).astype(np.float32)
            gamma = super()._read(f"{bn_pfx}.weight", cache=False).astype(np.float32)
            var = super()._read(f"{bn_pfx}.running_var", cache=False).astype(np.float32)
            inv_std = gamma / np.sqrt(var + 1e-5)
            arr = np.ascontiguousarray(w * inv_std[:, None, None])
            fp1 = super().source_fingerprint(conv_key)
            fp2 = super().source_fingerprint(bn_pfx + ".weight")
            fp = hashlib.sha256(f"pk_bnw:{fp1}:{fp2}".encode()).hexdigest()
            return arr, fp
        if rel.startswith("bnfold1d_b|"):
            _, bn_pfx = rel.split("|")
            gamma = super()._read(f"{bn_pfx}.weight", cache=False).astype(np.float32)
            beta = super()._read(f"{bn_pfx}.bias", cache=False).astype(np.float32)
            mean = super()._read(f"{bn_pfx}.running_mean", cache=False).astype(np.float32)
            var = super()._read(f"{bn_pfx}.running_var", cache=False).astype(np.float32)
            inv_std = gamma / np.sqrt(var + 1e-5)
            arr = np.ascontiguousarray(beta - mean * inv_std)
            fp1 = super().source_fingerprint(bn_pfx + ".bias")
            fp2 = super().source_fingerprint(bn_pfx + ".running_var")
            fp = hashlib.sha256(f"pk_bnb:{fp1}:{fp2}".encode()).hexdigest()
            return arr, fp
        if rel.startswith("lstm_bias|"):
            _, b1, b2 = rel.split("|")
            arr = np.ascontiguousarray(
                super()._read(b1, cache=False).astype(np.float32)
                + super()._read(b2, cache=False).astype(np.float32)
            )
            fp = hashlib.sha256(
                f"pk_lb:{super().source_fingerprint(b1)}:{super().source_fingerprint(b2)}".encode()
            ).hexdigest()
            return arr, fp
        if rel.startswith("pad2d|"):
            _, rs, cs, src = rel.split("|")
            arr = _pad_2d(super()._read(src, cache=False).astype(np.float32), int(rs), int(cs))
            fp = hashlib.sha256(f"pkp2:{rs}:{cs}:{super().source_fingerprint(src)}".encode()).hexdigest()
            return arr, fp
        if rel.startswith("pad1d|"):
            _, ns, src = rel.split("|")
            arr = _pad_1d(super()._read(src, cache=False).astype(np.float32), int(ns))
            fp = hashlib.sha256(f"pkp1:{ns}:{super().source_fingerprint(src)}".encode()).hexdigest()
            return arr, fp
        raise KeyError(f"Unknown virtual Parakeet-TDT weight: {name}")

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        if self._is_virtual(name):
            arr, _ = self._resolve_virtual(name)
            return arr
        return super()._read(name, cache=cache)

    def source_fingerprint(self, name: str) -> str:
        if self._is_virtual(name):
            _, fp = self._resolve_virtual(name)
            return fp
        return super().source_fingerprint(name)
