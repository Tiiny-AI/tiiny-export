"""Gemma4 text and image inference with local attention masks."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoProcessor, PreTrainedTokenizerBase

from tiiny_example.architectures.gemma4.dynamic import build_dynamic_gemma4_vision_inputs
from tiiny_example.architectures.gemma4.image_processor import build_vision_inputs
from tiiny_example.common.dynamic_vision import is_dynamic_vision_config, run_dynamic_vision
from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.tokenizers.tokenizer_utils import (
    build_tokenizer_from_dir,
)
from tiiny_example.llm.common.cache import load_attention_pair
from tiiny_example.llm.common.generation import GenerationConfig, generate_tokens


logger = get_logger(__name__)


class Gemma4Model(SessionOwner):
    """Run Gemma4 text graphs and the optional single-image encoder."""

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
            self.vision = self.open_session(
                self.model_dir / self.vision_config["hmm_path"],
                ports_path=vision_ports,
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
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        seed: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Generate from a prompt, or from embeddings with image features merged in."""
        if (prompt is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of prompt or inputs_embeds")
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
        prompt_ids: torch.Tensor | None = None
        if inputs_embeds is None:
            prompt_ids = self.preprocess_prompt(prompt)
            embeddings = F.embedding(prompt_ids, self.embedding_weight)
        else:
            embeddings = inputs_embeds
        input_length = int(embeddings.shape[1])
        limit = generation.token_limit(input_length, self.context_length)
        sampler = generation.make_sampler()

        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            inputs = {
                "hidden": F.pad(chunk, (0, 0, 0, self.prefill_length - current_length)),
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([current_length], dtype=torch.int32),
                "attention_mask": self._attention_mask(self.prefill_length, past_length),
            }
            logits = self.prefill.run_named(inputs, outputs=("logits",))["logits"]
        prefill_seconds = time.perf_counter() - start

        def decode_step(token_id: int, past_length: int) -> torch.Tensor:
            token_embeddings = F.embedding(torch.tensor([[token_id]]), self.embedding_weight)
            inputs = {
                "hidden": token_embeddings,
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([1], dtype=torch.int32),
                "attention_mask": self._attention_mask(1, past_length),
            }
            return self.decode.run_named(inputs, outputs=("logits",))["logits"]

        return generate_tokens(
            logits,
            decode_step,
            prompt_ids=prompt_ids,
            input_length=input_length,
            limit=limit,
            sampler=sampler,
            eos_ids=self.eos_ids,
            tokenizer=self.tokenizer,
            prefill_seconds=prefill_seconds,
            total_start=total_start,
        )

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
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        seed: int | None = None,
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
                min_p=min_p,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                seed=seed,
            )
        finally:
            self.image_span = None
        stats["vision_seconds"] = vision_seconds
        stats["total_seconds"] = time.perf_counter() - total_start
        return response, stats
