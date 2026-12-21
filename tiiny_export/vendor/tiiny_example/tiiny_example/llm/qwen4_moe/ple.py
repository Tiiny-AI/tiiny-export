"""Memory-mapped Q4_0 hashed n-gram lookup matching Qwen4MoeTextNGramEmbedding."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class MmapQ4PLELookup:
    """Memory-mapped Q4_0 hashed n-gram lookup matching Qwen4MoeTextNGramEmbedding."""

    def __init__(self, meta_path: str | Path) -> None:
        meta_path = Path(meta_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.ngram_size = int(meta["ngram_size"])
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = int(meta["heads_per_ngram"])
        self.ngram_heads = int(meta["ngram_heads"])
        self.ple_embed_dim = int(meta["ple_embed_dim"])
        self.head_dim = int(meta["head_dim"])
        self.group_size = int(meta["group_size"])
        self.row_bytes = int(meta["row_bytes"])
        self.num_rows = int(meta["num_rows"])
        self.eos_token_id = int(meta["eos_token_id"])
        self.n_groups = self.head_dim // self.group_size
        self.block_bytes = 2 + self.group_size // 2

        self.layer_multipliers = np.array(meta["layer_multipliers"], dtype=np.int64)
        self.head_vocab_sizes = np.array(meta["ngram_heads_vocab_sizes"], dtype=np.int64)
        self.head_offsets = np.array(meta["ngram_heads_offsets"], dtype=np.int64)

        table_path = meta_path.parent / meta["table_path"]
        self.table = np.memmap(str(table_path), dtype=np.uint8, mode="r", shape=(self.num_rows, self.row_bytes))
        self.reset()

    def reset(self) -> None:
        self.prev_tokens = np.full((self.context_len,), self.eos_token_id, dtype=np.int64)

    def _shift_right_ignore_eos(self, tokens: np.ndarray, shift: int) -> np.ndarray:
        if shift == 0:
            return tokens
        seq_len = tokens.shape[0]
        positions = np.arange(seq_len, dtype=np.int64)
        eos_pos = np.where(tokens == self.eos_token_id, positions, -1)
        prev_eos_inc = np.maximum.accumulate(eos_pos)
        prev_eos = np.concatenate((np.array([-1], dtype=np.int64), prev_eos_inc[:-1]))
        seg_start = prev_eos + 1
        pos_in_seg = positions - seg_start
        src_pos = positions - shift
        valid = (pos_in_seg >= shift) & (src_pos >= 0)
        gathered = tokens[np.maximum(src_pos, 0)]
        return np.where(valid, gathered, self.eos_token_id)

    def compute_ngram_ids(self, input_ids: np.ndarray) -> np.ndarray:
        """Compute ``(seq_len, ngram_heads)`` row indices and advance the rolling token history."""
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        seq_len = ids.shape[0]
        history = np.concatenate((self.prev_tokens, ids))
        self.prev_tokens = history[-self.context_len :].copy()

        shifted = [self._shift_right_ignore_eos(history, s) for s in range(self.ngram_size)]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start_idx = (ngram - 2) * self.heads_per_ngram
            end_idx = start_idx + self.heads_per_ngram
            mixed = shifted[0] * self.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed = np.bitwise_xor(mixed, shifted[pos] * self.layer_multipliers[pos])
            h_sizes = self.head_vocab_sizes[start_idx:end_idx]
            h_offsets = self.head_offsets[start_idx:end_idx]
            rem = np.mod(mixed[:, None], h_sizes[None, :])
            blocks.append(rem + h_offsets[None, :])

        return np.concatenate(blocks, axis=-1)[-seq_len:]

    def dequantize_rows(self, indices: np.ndarray) -> np.ndarray:
        """Gather and dequantize ``(*,)`` row indices into ``(*, head_dim)`` float16."""
        flat = indices.reshape(-1)
        raw = np.asarray(self.table[flat])
        blocks = raw.reshape(-1, self.n_groups, self.block_bytes)
        scales = blocks[:, :, :2].copy().view(np.float16).astype(np.float32)
        packed = blocks[:, :, 2:]
        lo = (packed & 0x0F).astype(np.int16) - 8
        hi = ((packed >> 4) & 0x0F).astype(np.int16) - 8
        unpacked = np.empty((packed.shape[0], self.n_groups, self.group_size), dtype=np.float32)
        unpacked[:, :, 0::2] = lo
        unpacked[:, :, 1::2] = hi
        out = (unpacked * scales).reshape(*indices.shape, self.head_dim)
        return out.astype(np.float16)

    def lookup(self, input_ids: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Return ``(1, seq_len, ple_embed_dim)`` float16 tensor for real token IDs."""
        if isinstance(input_ids, torch.Tensor):
            ids_np = input_ids.detach().cpu().numpy()
        else:
            ids_np = np.asarray(input_ids)
        ngram_ids = self.compute_ngram_ids(ids_np)
        emb = self.dequantize_rows(ngram_ids).reshape(1, ngram_ids.shape[0], self.ple_embed_dim)
        return torch.from_numpy(np.ascontiguousarray(emb))
