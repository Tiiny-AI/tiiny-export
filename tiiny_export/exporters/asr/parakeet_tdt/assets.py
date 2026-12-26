"""NeMo checkpoint & runtime asset extraction for Parakeet-TDT-0.6B-v3 (no NeMo dependency)."""

from __future__ import annotations

import hashlib
import os
import tarfile
import tempfile

import torch


CHECKPOINT_SUFFIX = "model_weights.ckpt"
_CACHE_DIRNAME = "tiiny_export_parakeet_tdt"

SPM_SUFFIX = "_tokenizer.model"
VOCAB_SUFFIX = "_vocab.txt"
SPE_VOCAB_SUFFIX = "_tokenizer.vocab"


def resolve_nemo_path(model_dir: str) -> str:
    """Return the ``.nemo`` archive path for a model directory (or the path itself)."""
    if os.path.isfile(model_dir) and model_dir.endswith(".nemo"):
        return os.path.abspath(model_dir)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    archives = sorted(f for f in os.listdir(model_dir) if f.endswith(".nemo"))
    if not archives:
        raise FileNotFoundError(f"No .nemo archive found in {model_dir}")
    if len(archives) > 1:
        raise RuntimeError(f"Multiple .nemo archives found in {model_dir}: {archives}")
    return os.path.join(os.path.abspath(model_dir), archives[0])


def archive_identity(nemo_path: str | os.PathLike[str]) -> str:
    """Cache key for data derived from one ``.nemo`` archive; changes when the archive does."""
    stat = os.stat(nemo_path)
    source = f"{os.path.realpath(nemo_path)}\0{stat.st_size}\0{stat.st_mtime_ns}"
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def _cache_dir(nemo_path: str) -> str:
    # Per user: the cached checkpoint is unpickled, so it must not come from a shared directory.
    root = os.path.join(tempfile.gettempdir(), f"{_CACHE_DIRNAME}-{os.getuid()}")
    os.makedirs(root, mode=0o700, exist_ok=True)
    if os.lstat(root).st_uid != os.getuid():
        raise PermissionError(f"Parakeet cache directory is owned by another user: {root}")
    cache = os.path.join(root, archive_identity(nemo_path))
    os.makedirs(cache, exist_ok=True)
    return cache


def _extract_member(nemo_path: str, member: tarfile.TarInfo, dest_dir: str) -> str:
    with tarfile.open(nemo_path) as tar:
        try:
            tar.extract(member, dest_dir, filter="data")
        except TypeError:  # Python < 3.12
            tar.extract(member, dest_dir)
    return os.path.join(dest_dir, member.name.lstrip("./"))


def extract_checkpoint(model_dir: str) -> str:
    """Extract ``model_weights.ckpt`` from the .nemo archive into temp cache."""
    nemo_path = resolve_nemo_path(model_dir)
    cache = _cache_dir(nemo_path)
    cached = os.path.join(cache, CHECKPOINT_SUFFIX)
    if os.path.isfile(cached):
        return cached
    with tarfile.open(nemo_path) as tar:
        member = next((m for m in tar.getmembers() if m.name.endswith(CHECKPOINT_SUFFIX)), None)
    if member is None:
        raise FileNotFoundError(f"{CHECKPOINT_SUFFIX} not found inside {nemo_path}")
    # Extract aside and rename, so an interrupted run cannot leave a truncated cache entry.
    with tempfile.TemporaryDirectory(dir=cache) as staging:
        os.replace(_extract_member(nemo_path, member, staging), cached)
    return cached


def extract_vocab_assets(model_dir: str, target_dir: str) -> dict[str, str]:
    """Extract the SentencePiece assets from the .nemo archive into ``target_dir``."""
    nemo_path = resolve_nemo_path(model_dir)
    work = os.path.join(_cache_dir(nemo_path), "vocab")
    os.makedirs(work, exist_ok=True)
    os.makedirs(target_dir, exist_ok=True)

    roles = {"spm": SPM_SUFFIX, "vocab": VOCAB_SUFFIX, "spe_vocab": SPE_VOCAB_SUFFIX}
    with tarfile.open(nemo_path) as tar:
        members = [
            m
            for m in tar.getmembers()
            if m.isfile() and any(m.name.endswith(suffix) for suffix in roles.values())
        ]

    out: dict[str, str] = {}
    for member in members:
        role = next(r for r, suffix in roles.items() if member.name.endswith(suffix))
        extracted = os.path.join(work, os.path.basename(member.name))
        if not os.path.isfile(extracted):
            with tempfile.TemporaryDirectory(dir=work) as staging:
                os.replace(_extract_member(nemo_path, member, staging), extracted)
        out[role] = extracted

    missing = sorted(set(roles) - set(out))
    if missing:
        raise FileNotFoundError(f"Missing tokenizer assets in {nemo_path}: {missing}")
    return out


def load_state_dict(model_dir: str) -> dict[str, torch.Tensor]:
    """Load the raw checkpoint (no NeMo), memory-mapped and on CPU."""
    return torch.load(extract_checkpoint(model_dir), map_location="cpu", mmap=True, weights_only=False)


def split_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """Partition the checkpoint into frontend, encoder, decoder_joint, and embedding tensors."""
    groups: dict[str, dict[str, torch.Tensor]] = {
        "mel": {},
        "encoder": {},
        "decoder_joint": {},
        "embedding": {},
        "tokenizer": {},
    }
    for key, value in sd.items():
        if key.startswith("preprocessor.featurizer."):
            groups["mel"][key[len("preprocessor.featurizer.") :]] = value
        elif key.startswith("encoder."):
            groups["encoder"][key[len("encoder.") :]] = value
        elif key.startswith("joint.enc."):
            groups["encoder"]["joint_enc." + key[len("joint.enc.") :]] = value
        elif key == "decoder.prediction.embed.weight":
            groups["embedding"]["weight"] = value
        elif key.startswith("decoder.prediction.dec_rnn.lstm."):
            groups["decoder_joint"][key[len("decoder.prediction.dec_rnn.") :]] = value
        elif key.startswith("joint."):
            groups["decoder_joint"][key[len("joint.") :]] = value
        else:
            raise KeyError(f"Unmapped checkpoint key: {key}")

    consumed = sum(len(group) for group in groups.values())
    if consumed != len(sd):
        raise RuntimeError(f"Checkpoint split lost tensors: {consumed} of {len(sd)}")
    return groups


def extract_embedding(model_dir: str) -> torch.Tensor:
    """Extract the predictor token embedding weight from the .nemo archive."""
    groups = split_state_dict(load_state_dict(model_dir))
    return groups["embedding"]["weight"].detach().cpu().contiguous()
