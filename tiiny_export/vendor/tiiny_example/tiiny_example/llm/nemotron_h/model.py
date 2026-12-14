"""Nemotron-H Craft runtime built on unified WeightPackage and CraftSession."""

from __future__ import annotations

import json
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
)
from tiiny_example.llm.special_tokenizers.tokenizer_utils import build_tokenizer_from_dir


logger = get_logger(__name__)


class NemotronHModel:
    """Run Nemotron-H Mamba2 + Attention + MoE Craft HMM graphs."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        load_start = time.perf_counter()
        import tiiny_runtime
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.context_length = int(config["context_length"])

        self.weight_manager = tiiny_runtime.WeightManager(0) if weight_manager is None else weight_manager
        install_weight_packages(config, self.model_dir, self.weight_manager)

        prefill_ports = self.model_dir / config["prefill_ports_path"] if config.get("prefill_ports_path") else None
        decode_ports = self.model_dir / config["decode_ports_path"] if config.get("decode_ports_path") else None
        self.prefill = load_session(
            self.model_dir / config["prefill_path"],
            self.weight_manager,
            ports_path=prefill_ports,
        )
        self.prefill_length = int(self.prefill.get_input_shape(0)[1])
        self.decode = load_session(
            self.model_dir / config["decode_path"],
            self.weight_manager,
            ports_path=decode_ports,
            dummy_all_caches=isinstance(self.prefill, CraftSession),
        )
        if self.decode.get_input_shape(0)[1] != 1:
            raise ValueError("Nemotron-H decode graph must accept one token")
        if isinstance(self.prefill, CraftSession) and isinstance(self.decode, CraftSession):
            self.prefill.bind_shared_caches(self.decode)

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
        if isinstance(self.prefill, CraftSession):
            self.prefill.reset_caches()
            if isinstance(self.decode, CraftSession):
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
        ids = self.preprocess_prompt(prompt)
        embeddings = F.embedding(ids, self.embedding_weight).to(torch.float16)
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

        self.reset_state()
        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            pad = self.prefill_length - current_length
            mask = np.zeros((1, self.prefill_length), dtype=np.float16)
            mask[:, :current_length] = 1
            logits = self.prefill.forward(
                [
                    F.pad(chunk, (0, 0, 0, pad)),
                    np.array([past_length], dtype=np.int32),
                    np.array([current_length], dtype=np.int32),
                    mask,
                ],
                outputs=(self.prefill.get_output_name(0),),
            )[0]
        prefill_seconds = time.perf_counter() - start

        generated: list[int] = []
        start = time.perf_counter()
        for step in range(max_new_tokens):
            step_logits = logits.reshape(-1, logits.shape[-1])[-1]
            token_id = int(step_logits.argmax().item() if sampler is None else sampler(step_logits, ids).item())
            if token_id in self.eos_ids:
                break
            generated.append(token_id)
            if len(generated) == max_new_tokens:
                break
            past_length = input_length + step
            token_embed = F.embedding(torch.tensor([[token_id]]), self.embedding_weight).to(torch.float16)
            logits = self.decode.forward(
                [
                    token_embed,
                    np.array([past_length], dtype=np.int32),
                    np.array([1], dtype=np.int32),
                    np.ones((1, 1), dtype=np.float16),
                ],
                outputs=(self.decode.get_output_name(0),),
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
