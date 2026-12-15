"""Nemotron-H Craft runtime built on unified WeightPackage and CraftSession."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerBase

from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.tokenizers.tokenizer_utils import build_tokenizer_from_dir
from tiiny_example.llm.common.cache import load_attention_pair
from tiiny_example.llm.common.generation import GenerationConfig, generate_tokens


logger = get_logger(__name__)


class NemotronHModel(SessionOwner):
    """Run Nemotron-H Mamba2 + Attention + MoE Craft HMM graphs."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        with self.loading_sessions(weight_manager):
            self._load_package(model_dir)

    def _load_package(self, model_dir: str | Path) -> None:
        load_start = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(config["context_length"])

        install_weight_packages(config, self.model_dir, self.weight_manager)

        self.prefill, self.decode = load_attention_pair(self, self.model_dir, config)
        self.prefill_length = self.prefill.input_shape("hidden")[1]
        if self.decode.input_shape("hidden")[1] != 1:
            raise ValueError("The decode graph must accept one token")

        tokenizer_dir = self.model_dir / config["tokenizer_dir"]
        self.tokenizer = build_tokenizer_from_dir(tokenizer_dir)
        self.embedding_weight = (
            load_file(str(self.model_dir / config["embedding_path"]))["weight"].to(torch.float16).contiguous()
        )
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        self.eos_ids = {eos_id} - {None}
        logger.info(
            "Loaded %s from %s in %.2fs",
            self.__class__.__name__,
            self.model_dir,
            time.perf_counter() - load_start,
        )

    def reset_state(self) -> None:
        self.prefill.reset_caches()
        self.prefill.bind_shared_caches(self.decode)

    def preprocess_prompt(self, prompt: str) -> torch.Tensor:
        kwargs = {"enable_thinking": False} if isinstance(self.tokenizer, PreTrainedTokenizerBase) else {}
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                **kwargs,
            )["input_ids"]
        return self.tokenizer(prompt, return_tensors="pt")["input_ids"]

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
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        seed: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        generation = GenerationConfig(
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            repetition_penalty,
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
        )

        total_start = time.perf_counter()
        ids = self.preprocess_prompt(prompt)
        embeddings = F.embedding(ids, self.embedding_weight).to(torch.float16)
        input_length = int(embeddings.shape[1])
        limit = generation.token_limit(input_length, self.context_length)
        sampler = generation.make_sampler()

        self.reset_state()
        # The recurrent branch multiplies by 1 for real tokens and 0 for padding.
        token_offsets = torch.arange(self.prefill_length)[None, :]
        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            pad = self.prefill_length - current_length
            inputs = {
                "hidden": F.pad(chunk, (0, 0, 0, pad)),
                "past": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([current_length], dtype=torch.int32),
                "linear_mask": (token_offsets < current_length).half(),
            }
            logits = self.prefill.run_named(inputs, outputs=("logits",))["logits"]
        prefill_seconds = time.perf_counter() - start

        def decode_step(token_id: int, past_length: int) -> torch.Tensor:
            token_embed = F.embedding(torch.tensor([[token_id]]), self.embedding_weight).to(torch.float16)
            inputs = {
                "hidden": token_embed,
                "past": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([1], dtype=torch.int32),
                "linear_mask": torch.ones((1, 1), dtype=torch.float16),
            }
            return self.decode.run_named(inputs, outputs=("logits",))["logits"]

        return generate_tokens(
            logits,
            decode_step,
            prompt_ids=ids,
            input_length=input_length,
            limit=limit,
            sampler=sampler,
            eos_ids=self.eos_ids,
            tokenizer=self.tokenizer,
            prefill_seconds=prefill_seconds,
            total_start=total_start,
        )
