"""Gemma4 text and image inference with local attention masks."""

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
from transformers import AutoProcessor, PreTrainedTokenizerBase

from tiiny_example.common.logging import get_logger
from tiiny_example.common.sampler import Sampler
from tiiny_example.common.session import (
    CraftSession,
    install_weight_packages,
    load_session,
    load_tcim,
)
from tiiny_example.common.vision import (
    build_dynamic_gemma4_vision_inputs,
    is_dynamic_vision_config,
    run_dynamic_vision,
)
from tiiny_example.llm.gemma4.image_processor import build_vision_inputs
from tiiny_example.llm.special_tokenizers.tokenizer_utils import (
    build_tokenizer_from_dir,
)


logger = get_logger(__name__)


class Gemma4Model:
    """Run Gemma4 text graphs and the optional single-image encoder."""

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
        eos_ids = json.loads(generation_path.read_text()).get("eos_token_id") if generation_path.exists() else None
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        self.eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple, set)) else [eos_ids]) - {None}

        self.image_span: tuple[int, int] | None = None
        self.vision_config = config.get("vision")
        self.processor = None
        self.vision = None
        if self.vision_config is not None:
            self.processor = AutoProcessor.from_pretrained(tokenizer_dir)
            vision_ports = (
                self.model_dir / self.vision_config["ports_path"] if self.vision_config.get("ports_path") else None
            )
            self.vision = load_session(
                self.model_dir / self.vision_config["hmm_path"],
                self.weight_manager,
                ports_path=vision_ports,
                tcim=tcim,
            )
        logger.info(
            "Loaded %s from %s in %.2fs",
            self.__class__.__name__,
            self.model_dir,
            time.perf_counter() - load_start,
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
        """Sliding window over absolute positions; image rows also see the whole image."""
        window = int(self.config["sliding_window"])
        mask_length = (window + sequence_length - 1 + 15) // 16 * 16
        rows = torch.arange(sequence_length)[:, None] + past_length
        columns = torch.arange(mask_length)[None, :] + max(0, past_length - window + 1)
        # The cache exposes a shifted window once it fills, including this chunk.
        visible = (columns <= rows) & (columns > rows - window)
        if self.image_span is not None and self.vision_config["bidirectional_attention"]:
            image_start, image_end = self.image_span
            visible |= (rows >= image_start) & (rows < image_end) & (columns >= image_start) & (columns < image_end)
        mask = torch.zeros((sequence_length, mask_length), dtype=torch.float16)
        mask.masked_fill_(~visible, torch.finfo(torch.float16).min)
        return mask[None, None]

    @torch.inference_mode()
    def generate(
        self,
        prompt: str | None = None,
        max_new_tokens: int = 128,
        *,
        inputs_embeds: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> tuple[str, dict[str, Any]]:
        """Generate from a prompt, or from embeddings with image features merged in."""
        if (prompt is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of prompt or inputs_embeds")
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
        prompt_ids: torch.Tensor | None = None
        if inputs_embeds is None:
            prompt_ids = self.preprocess_prompt(prompt)
            embeddings = F.embedding(prompt_ids, self.embedding_weight)
        else:
            embeddings = inputs_embeds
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
            mask = self._attention_mask(self.prefill_length, past_length)
            logits = self.prefill.forward(
                [
                    F.pad(chunk, (0, 0, 0, self.prefill_length - current_length)),
                    np.array([past_length], dtype=np.int32),
                    np.array([current_length], dtype=np.int32),
                    mask,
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

    @torch.inference_mode()
    def generate_images(
        self,
        prompt: str,
        images,
        max_new_tokens: int = 128,
        *,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> tuple[str, dict[str, Any]]:
        if self.vision is None:
            raise ValueError("This package has no vision graph")
        if len(images) != 1:
            raise ValueError("Gemma4 currently accepts one image per request")
        total_start = time.perf_counter()
        start = total_start
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": images[0]},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        encoded = self.processor(
            text=text,
            images=images,
            max_soft_tokens=self.vision_config["max_soft_tokens"],
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"]
        if input_ids.shape[1] > self.vision_config["prefill_limit"]:
            raise ValueError("Image and prompt exceed the exported single-image prefill capacity")
        image_mask = input_ids == self.vision_config["image_token_id"]
        positions = torch.nonzero(image_mask[0], as_tuple=False).flatten()
        if not positions.numel():
            raise ValueError("Processor did not create image token slots")
        embeddings = F.embedding(
            input_ids.masked_fill(image_mask, self.vision_config["pad_token_id"]),
            self.embedding_weight,
        )

        if is_dynamic_vision_config(self.config):
            inputs, compact = build_dynamic_gemma4_vision_inputs(
                encoded["pixel_values"].half(),
                encoded["image_position_ids"],
                self.vision_config,
            )
            arch = self.vision_config.get("architecture", "encoder")
            features = run_dynamic_vision(
                self.vision,
                inputs,
                family=f"gemma4_{arch}",
                active_tokens=int(compact.numel()),
                valid_indices=compact,
            )["image_embeds"][0]
        else:
            inputs, compact = build_vision_inputs(
                encoded["pixel_values"].half(),
                encoded["image_position_ids"],
                self.vision_config,
            )
            features = self.vision.forward([inputs[name] for name in self.vision.input_names])[0][0, compact]
        if features.shape[0] != positions.numel() or features.shape[-1] != embeddings.shape[-1]:
            raise ValueError("Vision output does not match image token slots and language embedding width")
        if not torch.isfinite(features).all():
            raise ValueError("Vision output contains NaN or infinity")
        embeddings[0, positions] = features

        self.image_span = (int(positions[0]), int(positions[-1]) + 1)
        vision_seconds = time.perf_counter() - start
        try:
            response, stats = self.generate(
                max_new_tokens=max_new_tokens,
                inputs_embeds=embeddings,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
            )
        finally:
            self.image_span = None
        stats["vision_seconds"] = vision_seconds
        stats["total_seconds"] = time.perf_counter() - total_start
        return response, stats
