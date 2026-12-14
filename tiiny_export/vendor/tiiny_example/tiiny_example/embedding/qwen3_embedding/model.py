"""Last-token text embeddings from a Qwen3 text graph."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import Closeable
from tiiny_example.embedding.common.model import TextEncoderModel


logger = get_logger(__name__)

DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"


class Qwen3EmbeddingModel(Closeable):
    """Encode queries and documents, then compare them by cosine similarity."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.encoder = TextEncoderModel(self.model_dir, weight_manager=weight_manager)
        logger.info("Loaded %s from %s in %.2fs", type(self).__name__, self.model_dir, time.perf_counter() - t0)

    def preprocess(self, text: str, mode: str = "document", instruction: str = DEFAULT_INSTRUCTION) -> torch.Tensor:
        if mode == "query":
            text = f"Instruct: {instruction}\nQuery:{text}"
        elif mode not in ("document", "plain"):
            raise ValueError(f"Unknown embedding mode: {mode}")
        return self.encoder.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.encoder.context_length,
        )["input_ids"]

    @torch.inference_mode()
    def encode(
        self,
        texts: str | list[str],
        mode="document",
        normalize=None,
        instruction=DEFAULT_INSTRUCTION,
    ) -> torch.Tensor:
        texts = [texts] if isinstance(texts, str) else texts
        if not texts:
            raise ValueError("Provide at least one text")
        normalize = self.encoder.config.get("normalize", True) if normalize is None else normalize
        vectors = []
        for text in texts:
            vector = self.encoder.forward(self.preprocess(text, mode, instruction))
            vectors.append(F.normalize(vector, dim=-1) if normalize else vector)
        return torch.stack(vectors)

    @staticmethod
    def similarity(queries: torch.Tensor, documents: torch.Tensor) -> torch.Tensor:
        return F.normalize(queries, dim=-1) @ F.normalize(documents, dim=-1).T

    def close(self) -> None:
        self.encoder.close()
