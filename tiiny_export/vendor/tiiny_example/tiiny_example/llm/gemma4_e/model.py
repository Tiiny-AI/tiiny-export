"""Gemma4 E2B/E4B inference with per-layer embeddings and shared KV caches."""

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


class Gemma4EModel(SessionOwner):
    """Run Gemma4 E text graphs and the optional single-image encoder."""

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

        self.per_layer_weight = (
            load_file(str(self.model_dir / config["per_layer_embedding_path"]))["weight"].to(torch.float16).contiguous()
        )
        self.per_layer_shape = self.prefill.input_shape("per_layer_embeddings")[-2:]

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
        """Causal sliding window over absolute positions, including image tokens."""
        window = int(self.config["sliding_window"])
        mask_length = (window + sequence_length - 1 + 15) // 16 * 16
        rows = torch.arange(sequence_length)[:, None] + past_length
        columns = torch.arange(mask_length)[None, :] + max(0, past_length - window + 1)
        # The cache exposes a shifted window once it fills, including this chunk.
        visible = (columns <= rows) & (columns > rows - window)
        mask = torch.zeros((sequence_length, mask_length), dtype=torch.float16)
        mask.masked_fill_(~visible, torch.finfo(torch.float16).min)
        return mask[None, None]

    def _embed_tokens(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = F.embedding(input_ids, self.embedding_weight)
        per_layer_embeddings = F.embedding(input_ids, self.per_layer_weight).reshape(
            *input_ids.shape, *self.per_layer_shape
        )
        return embeddings, per_layer_embeddings

    @torch.inference_mode()
    def generate(
        self,
        prompt: str | None = None,
        max_new_tokens: int = 128,
        *,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_embeddings: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        seed: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Generate from a prompt, or explicit token and per-layer embeddings."""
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
        if prompt is not None:
            if inputs_embeds is not None or per_layer_embeddings is not None:
                raise ValueError("Pass a prompt or both embedding tensors")
            prompt_ids = self.preprocess_prompt(prompt)
            embeddings, per_layer_embeddings = self._embed_tokens(prompt_ids)
        else:
            if inputs_embeds is None or per_layer_embeddings is None:
                raise ValueError("Both inputs_embeds and per_layer_embeddings are required")
            embeddings = inputs_embeds
        if per_layer_embeddings.shape != (*embeddings.shape[:2], *self.per_layer_shape):
            raise ValueError("Per-layer embeddings must match the token sequence and exported shape")
        input_length = int(embeddings.shape[1])
        limit = generation.token_limit(input_length, self.context_length)
        sampler = generation.make_sampler()

        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            values = per_layer_embeddings[:, past_length : past_length + current_length]
            values = F.pad(values, (0, 0, 0, 0, 0, self.prefill_length - current_length))
            inputs = {
                "hidden": F.pad(chunk, (0, 0, 0, self.prefill_length - current_length)),
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([current_length], dtype=torch.int32),
                "attention_mask": self._attention_mask(self.prefill_length, past_length),
                "per_layer_embeddings": values,
            }
            logits = self.prefill.run_named(inputs, outputs=("logits",))["logits"]
        prefill_seconds = time.perf_counter() - start

        def decode_step(token_id: int, past_length: int) -> torch.Tensor:
            token_embeddings, token_per_layer_embeddings = self._embed_tokens(torch.tensor([[token_id]]))
            inputs = {
                "hidden": token_embeddings,
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([1], dtype=torch.int32),
                "attention_mask": self._attention_mask(1, past_length),
                "per_layer_embeddings": token_per_layer_embeddings,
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
        embeddings, per_layer_embeddings = self._embed_tokens(
            input_ids.masked_fill(image_mask, self.vision_config["pad_token_id"])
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

        vision_seconds = time.perf_counter() - start
        response, stats = self.generate(
            max_new_tokens=max_new_tokens,
            inputs_embeds=embeddings,
            per_layer_embeddings=per_layer_embeddings,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
        )
        stats["vision_seconds"] = vision_seconds
        stats["total_seconds"] = time.perf_counter() - total_start
        return response, stats
