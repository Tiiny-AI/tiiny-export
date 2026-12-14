"""Normalized text/image embeddings from a Qwen3-VL package."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import Closeable
from tiiny_example.embedding.common.vision_model import Qwen3VLTextEncoderModel


logger = get_logger(__name__)


class Qwen3VLEmbeddingModel(Closeable):
    """Embed a prompt, optionally with images, and compare embeddings."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.encoder = Qwen3VLTextEncoderModel(self.model_dir, weight_manager=weight_manager)
        logger.info("Loaded %s from %s in %.2fs", type(self).__name__, self.model_dir, time.perf_counter() - t0)

    @torch.inference_mode()
    def encode(
        self,
        text="",
        images=None,
        instruction="Represent the user's input.",
        vision_bucket=None,
    ) -> torch.Tensor:
        images = images or []
        content = [{"type": "image", "image": image} for image in images]
        content.append({"type": "text", "text": text})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": instruction}]},
            {"role": "user", "content": content},
        ]
        encoded, info = self.encoder.preprocess(messages, images, vision_bucket)
        return F.normalize(self.encoder.forward(encoded, info), dim=-1).unsqueeze(0)

    @staticmethod
    def similarity(queries: torch.Tensor, documents: torch.Tensor) -> torch.Tensor:
        return F.normalize(queries, dim=-1) @ F.normalize(documents, dim=-1).T

    def close(self) -> None:
        self.encoder.close()
