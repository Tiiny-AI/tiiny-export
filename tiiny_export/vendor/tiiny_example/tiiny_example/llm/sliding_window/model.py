"""Text LLM with a host-built sliding-window attention mask."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerBase

from tiiny_example.common.logging import get_logger
from tiiny_example.common.sampler import Sampler
from tiiny_example.common.session import (
    CraftSession,
    install_weight_packages,
    load_session,
    load_tcim,
)
from tiiny_example.llm.special_tokenizers.tokenizer_utils import (
    build_tokenizer_from_dir,
)


logger = get_logger(__name__)


class SlidingLLMModel:
    """Load the graph pair and add the local attention mask on every step."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        load_start = time.perf_counter()
        tcim = load_tcim()

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(config["context_length"])
        self.weight_manager = weight_manager if weight_manager is not None else tcim.runtime.WeightManager(0)
        install_weight_packages(config, self.model_dir, self.weight_manager, tcim=tcim)

        prefill_path = self.model_dir / config["prefill_path"]
        decode_path = self.model_dir / config["decode_path"]
        prefill_ports = self.model_dir / config["prefill_ports_path"] if config.get("prefill_ports_path") else None
        decode_ports = self.model_dir / config["decode_ports_path"] if config.get("decode_ports_path") else None

        self.prefill = load_session(prefill_path, self.weight_manager, ports_path=prefill_ports, tcim=tcim)
        self.prefill_length = self.prefill.get_input_shape(0)[1]
        if isinstance(self.prefill, CraftSession):
            self.cache_names = list(self.prefill.cache_names)
            self.decode = load_session(
                decode_path,
                self.weight_manager,
                ports_path=decode_ports,
                dummy_all_caches=True,
                tcim=tcim,
            )
            if self.decode.get_input_shape(0)[1] != 1:
                raise ValueError("The decode graph must accept one token")
            self.prefill.bind_shared_caches(self.decode)
        else:
            self.cache_names = [
                name
                for name in (self.prefill.get_input_name(i) for i in range(self.prefill.get_num_inputs()))
                if re.fullmatch(
                    r"(?:model_layers_\d+_self_attn_[kv]cache_input|past_(?:key|value)_cache_\d+)",
                    name,
                )
            ]
            self.decode = load_session(
                decode_path,
                self.weight_manager,
                ports_path=decode_ports,
                dummy_inputs=self.cache_names,
                tcim=tcim,
            )
            if self.decode.get_input_shape(0)[1] != 1:
                raise ValueError("The decode graph must accept one token")
            for name in self.cache_names:
                self.decode.set_runtime_input(name, self.prefill.model.get_dev_input(name))

        tokenizer_dir = self.model_dir / config["tokenizer_dir"]
        self.tokenizer = build_tokenizer_from_dir(tokenizer_dir)
        embedding_path = self.model_dir / config["embedding_path"]
        self.embedding_weight = load_file(str(embedding_path))["weight"].to(torch.float16).contiguous()

        generation_path = tokenizer_dir / "generation_config.json"
        eos_ids = (
            json.loads(generation_path.read_text(encoding="utf-8")).get("eos_token_id")
            if generation_path.exists()
            else None
        )
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        self.eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple, set)) else [eos_ids]) - {None}
        logger.info(
            "Loaded %s from %s in %.2fs", self.__class__.__name__, self.model_dir, time.perf_counter() - load_start
        )

    def preprocess_prompt(self, prompt: str) -> torch.Tensor:
        kwargs = {"enable_thinking": False} if isinstance(self.tokenizer, PreTrainedTokenizerBase) else {}
        encoded = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **kwargs,
        )
        return encoded["input_ids"]

    def _attention_mask(self, sequence_length: int, past_length: int) -> torch.Tensor:
        """Sliding window over absolute positions."""
        window = int(self.config["sliding_window"])
        mask_length = (window + sequence_length - 1 + 15) // 16 * 16
        rows = torch.arange(sequence_length)[:, None] + past_length
        columns = torch.arange(mask_length)[None, :] + max(0, past_length - window + 1)
        # The cache exposes a shifted window once it fills, including this chunk.
        visible = (columns <= rows) & (columns > rows - window)
        mask = torch.zeros((sequence_length, mask_length), dtype=torch.float16)
        mask.masked_fill_(~visible, torch.finfo(torch.float16).min)
        return mask[None, None]

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> tuple[str, dict[str, Any]]:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if temperature < 0.0:
            raise ValueError("temperature must be non-negative")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be positive")

        total_start = time.perf_counter()
        prompt_ids = self.preprocess_prompt(prompt)
        embeddings = F.embedding(prompt_ids, self.embedding_weight)
        input_length = int(embeddings.shape[1])

        if not 0 < input_length < self.context_length:
            raise ValueError(f"Prompt must contain 1 to {self.context_length - 1} tokens")
        max_new_tokens = min(max_new_tokens, self.context_length - input_length)

        sampler: Sampler | None = None
        if temperature > 0.0 or repetition_penalty != 1.0:
            sampler = Sampler(
                temperature=1.0 if temperature == 0.0 else temperature,
                top_k=0 if temperature == 0.0 else top_k,
                top_p=1.0 if temperature == 0.0 else top_p,
                repetition_penalty=repetition_penalty,
            )

        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            chunk = F.pad(chunk, (0, 0, 0, self.prefill_length - current_length))
            logits = self.prefill.forward(
                [
                    chunk,
                    np.array([past_length], dtype=np.int32),
                    np.array([current_length], dtype=np.int32),
                    self._attention_mask(chunk.shape[1], past_length),
                ]
            )[0]
        prefill_seconds = time.perf_counter() - start

        generated: list[int] = []
        start = time.perf_counter()
        for past_length in range(input_length, input_length + max_new_tokens):
            step_logits = logits.reshape(-1, logits.shape[-1])[-1]
            token_id = int(step_logits.argmax().item() if sampler is None else sampler(step_logits, prompt_ids).item())
            if token_id in self.eos_ids:
                break
            generated.append(token_id)
            if len(generated) == max_new_tokens:
                break
            token_embeddings = F.embedding(torch.tensor([[token_id]]), self.embedding_weight)
            logits = self.decode.forward(
                [
                    token_embeddings,
                    np.array([past_length], dtype=np.int32),
                    np.array([1], dtype=np.int32),
                    self._attention_mask(1, past_length),
                ]
            )[0]
        decode_seconds = time.perf_counter() - start
        total_seconds = time.perf_counter() - total_start
        generated_tokens = len(generated)

        return self.tokenizer.decode(generated, skip_special_tokens=True), {
            "prompt_tokens": input_length,
            "generated_tokens": generated_tokens,
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "prefill_tps": input_length / prefill_seconds if prefill_seconds > 0 else 0.0,
            "decode_tps": generated_tokens / decode_seconds if decode_seconds > 0 else 0.0,
            "total_seconds": total_seconds,
        }
