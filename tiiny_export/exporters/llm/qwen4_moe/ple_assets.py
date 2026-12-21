"""Streaming Q4_0 exporter for Qwen4-MoE Per-Layer Embedding (PLE) n-gram tables.

Qwen4-35B-A3B stores a ~20.5B-value hashed n-gram embedding table at layer 1
(``ple_layer_ids=[2]``) split across 128 safetensors shards
(``shard_0.weight .. shard_127.weight``). Loading the full BF16 table requires
~41 GB RAM, so this exporter streams one shard at a time and packs each
``head_dim`` (128) row into symmetric group-32 Q4_0 blocks:

    per group of 32 floats:
      - 2 bytes  : float16 scale (absmax / 7.0)
      - 16 bytes : 32 signed 4-bit integers in [-7, 7], stored as (q + 8)
                   packed two nibbles per uint8 (low nibble = even index,
                   high nibble = odd index)
    total per 128-d row = 4 * 18 = 72 bytes (~11.52 GB for 160M rows).

At runtime on Tiiny Pocket, the binary is memory-mapped (``mmap``) and 16
rows per token are gathered + dequantized on CPU in microseconds with near-zero
dedicated RSS.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def quantize_rows_q4_0(rows: np.ndarray, group_size: int = 32) -> np.ndarray:
    """Quantize FP32 array ``(N, D)`` into packed uint8 ``(N, (D // G) * (2 + G // 2))``."""
    n, dim = rows.shape
    if dim % group_size != 0:
        raise ValueError(f"PLE head_dim ({dim}) must be divisible by group_size ({group_size})")
    n_groups = dim // group_size
    grouped = rows.reshape(n, n_groups, group_size)
    absmax = np.max(np.abs(grouped), axis=-1)  # (N, G)
    scales = (absmax / 7.0).astype(np.float16)
    inv_scales = np.where(scales > 0, 1.0 / scales.astype(np.float32), 0.0)
    q = np.rint(grouped * inv_scales[..., None]).clip(-7.0, 7.0).astype(np.int16) + 8  # [1..15]
    q_u8 = q.astype(np.uint8)
    packed = q_u8[..., 0::2] | (q_u8[..., 1::2] << 4)  # (N, G, group_size // 2)
    scale_bytes = scales.view(np.uint8).reshape(n, n_groups, 2)
    blocks = np.concatenate((scale_bytes, packed), axis=-1)  # (N, G, 2 + group_size // 2)
    return np.ascontiguousarray(blocks.reshape(n, -1))


def _load_weight_map(model_dir: Path) -> dict[str, Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        return {k: model_dir / v for k, v in raw["weight_map"].items()}
    single = model_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}
    raise FileNotFoundError(f"No safetensors weights found in {model_dir}")


def _read_tensor(weight_map: dict[str, Path], key: str) -> torch.Tensor | None:
    path = weight_map.get(key)
    if path is None:
        return None
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def export_ple_tables(
    *,
    model_dir: str | Path,
    output_dir: str | Path,
    group_size: int = 32,
    chunk_rows: int = 65536,
) -> dict[str, Any]:
    """Stream Qwen4 PLE n-gram embedding shards to mmap-ready Q4_0 files + metadata."""
    model_path = Path(model_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    text_cfg = raw_cfg.get("text_config", raw_cfg)
    ple_layer_ids = [int(v) for v in (text_cfg.get("ple_layer_ids") or ())]
    if not ple_layer_ids:
        return {}
    if len(ple_layer_ids) != 1:
        raise ValueError(f"Qwen4-MoE Craft exporter currently expects exactly 1 PLE layer, got {ple_layer_ids}")

    ple_layer_id = ple_layer_ids[0]  # 1-based layer id (e.g. 2 -> layers.1)
    layer_idx = ple_layer_id - 1
    ple_layer_index = 0
    ngram_size = int(text_cfg.get("ngram_size", 3))
    heads_per_ngram = int(text_cfg.get("heads_per_ngram", 8))
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ple_embed_dim = int(text_cfg.get("ple_embed_dim", text_cfg["hidden_size"]))
    head_dim = ple_embed_dim // ngram_heads
    eos_raw = text_cfg.get("eos_token_id", 248044)
    eos_token_id = int(eos_raw[0] if isinstance(eos_raw, list) else eos_raw)
    seed = int(text_cfg.get("seed", 42))
    vocab_size = int(text_cfg["vocab_size"])
    ngram_vocab_size_base = int(text_cfg.get("ngram_vocab_size_base", 10_000_000))

    weight_map = _load_weight_map(model_path)
    prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding"
    if not any(k.startswith(prefix) for k in weight_map):
        prefix = f"model.layers.{layer_idx}.ple.ple_embedding"

    # Load saved integer buffers or compute identically to transformers
    mult_t = _read_tensor(weight_map, f"{prefix}.layer_multipliers")
    sizes_t = _read_tensor(weight_map, f"{prefix}.ngram_heads_vocab_sizes")
    offsets_t = _read_tensor(weight_map, f"{prefix}.ngram_heads_offsets")

    if mult_t is not None:
        layer_multipliers = [int(x) for x in mult_t.tolist()]
    else:
        layer_multipliers = build_layer_multipliers(vocab_size, ngram_size, ple_layer_index, seed)

    if sizes_t is not None and offsets_t is not None:
        head_vocab_sizes = [int(x) for x in sizes_t.tolist()]
        head_offsets = [int(x) for x in offsets_t.tolist()]
    else:
        head_vocab_sizes = []
        head_offsets = []
        total = 0
        for h_idx in range(ngram_heads):
            sz = find_nth_prime_after(ngram_vocab_size_base - 1, ple_layer_index * ngram_heads + h_idx + 1)
            head_vocab_sizes.append(sz)
            head_offsets.append(total)
            total += sz

    # Discover sharded vs unsharded ngram_embedding tensors
    shard_prefix = f"{prefix}.ngram_embedding.shard_"
    shard_keys: list[tuple[int, str]] = []
    for k in weight_map:
        if k.startswith(shard_prefix) and k.endswith(".weight"):
            idx_str = k[len(shard_prefix) : -len(".weight")]
            shard_keys.append((int(idx_str), k))
    shard_keys.sort(key=lambda item: item[0])

    if shard_keys:
        tensor_keys = [k for _, k in shard_keys]
    elif f"{prefix}.ngram_embedding.weight" in weight_map:
        tensor_keys = [f"{prefix}.ngram_embedding.weight"]
    else:
        raise FileNotFoundError(f"Could not locate PLE ngram_embedding tensors under prefix {prefix}")

    bin_name = "ple_ngram_q4.bin"
    meta_name = "ple_meta.json"
    bin_path = out_path / bin_name
    meta_path = out_path / meta_name

    # Adjust group_size for tiny synthetic tests if head_dim < group_size
    eff_group = group_size if head_dim % group_size == 0 else min(group_size, head_dim)
    if head_dim % eff_group != 0:
        eff_group = math.gcd(head_dim, group_size)
    row_bytes = (head_dim // eff_group) * (2 + eff_group // 2)

    total_rows = 0
    with open(bin_path, "wb") as fout:
        for key in tensor_keys:
            fpath = weight_map[key]
            with safe_open(str(fpath), framework="pt", device="cpu") as sf:
                slice_obj = sf.get_slice(key)
                shape = slice_obj.get_shape()
                if len(shape) != 2 or int(shape[1]) != head_dim:
                    raise ValueError(f"Unexpected PLE shard shape {shape} for {key}, expected (*, {head_dim})")
                n_rows = int(shape[0])
                for start in range(0, n_rows, chunk_rows):
                    end = min(start + chunk_rows, n_rows)
                    block = slice_obj[start:end, :].to(torch.float32).numpy()
                    packed = quantize_rows_q4_0(block, group_size=eff_group)
                    fout.write(packed.tobytes())
                total_rows += n_rows

    meta = {
        "format": "q4_0",
        "table_path": bin_name,
        "layer_idx": layer_idx,
        "ple_layer_ids": ple_layer_ids,
        "ngram_size": ngram_size,
        "heads_per_ngram": heads_per_ngram,
        "ngram_heads": ngram_heads,
        "ple_embed_dim": ple_embed_dim,
        "head_dim": head_dim,
        "group_size": eff_group,
        "row_bytes": row_bytes,
        "num_rows": total_rows,
        "eos_token_id": eos_token_id,
        "layer_multipliers": layer_multipliers,
        "ngram_heads_vocab_sizes": head_vocab_sizes,
        "ngram_heads_offsets": head_offsets,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"ple_meta_path": meta_name, "ple_table_path": bin_name}
