"""Chunked bidirectional text graph shared by the Qwen3 embedding/reranker packages."""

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


class TextEncoderModel(SessionOwner):
    """Load one text graph and run it in fixed-length chunks."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        with self.loading_sessions(weight_manager):
            self._load_package(model_dir)

    def _load_package(self, model_dir: str | Path) -> None:
        t0 = time.perf_counter()

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text())
        self.context_length = int(self.config["context_length"])
        install_weight_packages(self.config, self.model_dir, self.weight_manager)
        ports_path = (
            self.model_dir / self.config["prefill_ports_path"] if self.config.get("prefill_ports_path") else None
        )
        self.model = self.open_session(
            self.model_dir / self.config["hmm_model_path"],
            ports_path=ports_path,
        )
        self.chunk_length = self.model.get_input_shape(0)[1]
        self.tokenizer = build_tokenizer_from_dir(self.model_dir / self.config["tokenizer_path"])
        self.embedding_weight = (
            load_file(str(self.model_dir / self.config["token_embedding_path"]))["weight"]
            .to(torch.float16)
            .contiguous()
        )
        logger.info("Loaded %s from %s in %.2fs", type(self).__name__, self.model_dir, time.perf_counter() - t0)

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Run every chunk and return the hidden state of the final token."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError("Each graph request must contain one token sequence")
        length = input_ids.shape[1]
        if not 0 < length <= self.context_length:
            raise ValueError(f"Input must contain 1 to {self.context_length} tokens")
        logits = None
        for past_length in range(0, length, self.chunk_length):
            chunk = input_ids[:, past_length : past_length + self.chunk_length]
            current_length = chunk.shape[1]
            pad = self.chunk_length - current_length
            logits = self.model.forward(
                [
                    F.pad(F.embedding(chunk, self.embedding_weight), (0, 0, 0, pad)),
                    torch.tensor([past_length], dtype=torch.int32),
                    torch.tensor([current_length], dtype=torch.int32),
                ]
            )[0]
        # The exported final layer selects the last valid token within each chunk.
        return logits.reshape(-1, logits.shape[-1])[-1].float().clone()
