"""Score query/document relevance with the exported yes/no projection."""

from __future__ import annotations

import time
from pathlib import Path

import torch

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import Closeable
from tiiny_example.embedding.common.model import TextEncoderModel


logger = get_logger(__name__)

DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Qwen3RerankerModel(Closeable):
    """Build the judge prompt, then read the yes/no logits."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.encoder = TextEncoderModel(self.model_dir, weight_manager=weight_manager)
        logger.info("Loaded %s from %s in %.2fs", type(self).__name__, self.model_dir, time.perf_counter() - t0)

    def preprocess(self, query: str, document: str, instruction: str = DEFAULT_INSTRUCTION) -> torch.Tensor:
        tokenizer = self.encoder.tokenizer
        prefix = tokenizer.encode(PREFIX, add_special_tokens=False)
        suffix = tokenizer.encode(SUFFIX, add_special_tokens=False)
        budget = self.encoder.context_length - len(prefix) - len(suffix)
        if budget < 1:
            raise ValueError("Context length is too small for the reranker template")
        text = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"
        tokens = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=budget)
        return torch.tensor([prefix + tokens + suffix], dtype=torch.long)

    @torch.inference_mode()
    def score(
        self,
        query: str,
        documents: str | list[str],
        instruction: str = DEFAULT_INSTRUCTION,
    ) -> torch.Tensor:
        documents = [documents] if isinstance(documents, str) else documents
        if not documents:
            raise ValueError("Provide at least one document")
        order = self.encoder.config["score_token_order"]
        scores = []
        for document in documents:
            logits = self.encoder.forward(self.preprocess(query, document, instruction))
            scores.append(logits[[order.index("yes"), order.index("no")]].softmax(dim=-1)[0])
        return torch.stack(scores)

    def close(self) -> None:
        self.encoder.close()
