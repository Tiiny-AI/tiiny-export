"""Score query/document relevance with the exported yes/no projection."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import Closeable
from tiiny_example.embedding.common.vision_model import Qwen3VLTextEncoderModel


logger = get_logger(__name__)

SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)


class Qwen3VLRerankerModel(Closeable):
    """Build the judge prompt over text and images, then read the yes/no logits."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.encoder = Qwen3VLTextEncoderModel(self.model_dir, weight_manager=weight_manager)
        logger.info("Loaded %s from %s in %.2fs", type(self).__name__, self.model_dir, time.perf_counter() - t0)

    @torch.inference_mode()
    def score(
        self,
        query,
        document="",
        query_images=None,
        document_images=None,
        instruction="Retrieve images or text relevant to the user's query.",
        vision_bucket=None,
    ) -> torch.Tensor:
        query_images, document_images = query_images or [], document_images or []
        content = [
            {"type": "text", "text": "<Instruct>: " + instruction},
            {"type": "text", "text": "<Query>:"},
            *({"type": "image", "image": image} for image in query_images),
            {"type": "text", "text": query},
            {"type": "text", "text": "\n<Document>:"},
            *({"type": "image", "image": image} for image in document_images),
            {"type": "text", "text": document},
        ]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": content},
        ]
        encoded, info = self.encoder.preprocess(messages, query_images + document_images, vision_bucket)
        logits = self.encoder.forward(encoded, info)
        order = self.encoder.config["score_token_order"]
        return logits[[order.index("yes"), order.index("no")]].softmax(dim=-1)[0]

    def close(self) -> None:
        self.encoder.close()
