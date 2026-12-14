"""Bidirectional mean-pooled embeddings with fixed sequence buckets."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.tokenizers.tokenizer_utils import (
    build_tokenizer_from_dir,
)


logger = get_logger(__name__)


class Nemotron3EmbeddingModel(SessionOwner):
    """Pick one whole-sequence bucket per request and mean-pool its graph output."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        with self.loading_sessions(weight_manager):
            self._load_package(model_dir)

    def _load_package(self, model_dir: str | Path) -> None:
        t0 = time.perf_counter()

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text())
        self.lengths = sorted(self.config["input_sequence_lengths"])
        self.tokenizer = build_tokenizer_from_dir(self.model_dir / self.config["tokenizer_path"])
        self.embedding_weight = (
            load_file(str(self.model_dir / self.config["token_embedding_path"]))["weight"]
            .to(torch.float16)
            .contiguous()
        )
        install_weight_packages(self.config, self.model_dir, self.weight_manager)
        ports_map = self.config.get("hmm_ports_paths") or {}
        # Stripped larger buckets reuse the weights of the first one, so load ascending.
        self.sessions = {
            length: self.open_session(
                self.model_dir / self.config["hmm_model_paths"][str(length)],
                ports_path=(self.model_dir / ports_map[str(length)]) if str(length) in ports_map else None,
            )
            for length in self.lengths
        }
        logger.info("Loaded %s from %s in %.2fs", type(self).__name__, self.model_dir, time.perf_counter() - t0)

    def preprocess(self, text: str, mode="document") -> torch.Tensor:
        if mode not in ("query", "document", "plain"):
            raise ValueError(f"Unknown embedding mode: {mode}")
        prefix = {"query": "query: ", "document": "passage: ", "plain": ""}[mode]
        return self.tokenizer(
            prefix + text,
            return_tensors="pt",
            truncation=True,
            max_length=self.lengths[-1],
        )["input_ids"]

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, bucket=None) -> torch.Tensor:
        length = ids.shape[1]
        if bucket is None:
            bucket = next((n for n in self.lengths if n >= length), None)
        if bucket not in self.lengths or not 0 < length <= bucket:
            raise ValueError("Token sequence does not fit a declared embedding bucket")
        embeddings = F.pad(F.embedding(ids, self.embedding_weight), (0, 0, 0, bucket - length))
        # Every query row can see real keys, including padded rows; pooling discards padded tokens.
        mask = torch.full((1, 1, bucket, bucket), torch.finfo(torch.float16).min, dtype=torch.float16)
        mask[..., :length] = 0
        pooling = torch.zeros((1, bucket), dtype=torch.float16)
        pooling[:, :length] = 1
        output = self.sessions[bucket].forward([embeddings, mask, pooling])[0]
        return output.reshape(-1).float().clone()

    @torch.inference_mode()
    def encode(self, texts: str | list[str], mode="document") -> torch.Tensor:
        texts = [texts] if isinstance(texts, str) else texts
        if not texts:
            raise ValueError("Provide at least one text")
        return torch.stack([self.forward(self.preprocess(text, mode)) for text in texts])

    @staticmethod
    def similarity(queries, documents):
        return F.normalize(queries, dim=-1) @ F.normalize(documents, dim=-1).T
