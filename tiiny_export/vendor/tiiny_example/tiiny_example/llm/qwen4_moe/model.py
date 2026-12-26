"""Qwen4-MoE text and image inference with Hyper-Connections & mmap Q4_0 PLE."""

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

from tiiny_example.architectures.qwen3_vl.dynamic import build_dynamic_qwen_vision_inputs, resolve_qwen_vision_head_dims
from tiiny_example.architectures.qwen3_vl.image_processor import ImageBucket, Qwen3VLImageProcessor
from tiiny_example.architectures.qwen3_vl.rope import find_image_token_spans, get_mrope_position_ids
from tiiny_example.common.dynamic_vision import run_dynamic_vision
from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.session import HmSession
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.tokenizers.tokenizer_utils import build_tokenizer_from_dir
from tiiny_example.llm.common.cache import load_attention_pair
from tiiny_example.llm.common.generation import GenerationConfig, generate_tokens
from tiiny_example.llm.qwen4_moe.ple import MmapQ4PLELookup


logger = get_logger(__name__)


class _Qwen4VLImageProcessor(Qwen3VLImageProcessor):
    """Qwen3VLImageProcessor variant that avoids Qwen4's remote-code AutoProcessor hook."""

    def __init__(self, package_path: str | Path, config: dict[str, Any]):
        from transformers import Qwen3VLProcessor

        self.package_path = Path(package_path).expanduser().resolve()
        hf_model_path = self.package_path / config["hf_model_path"]
        if not hf_model_path.is_dir():
            raise FileNotFoundError(f"Embedded processor directory does not exist: {hf_model_path}")

        self.processor = Qwen3VLProcessor.from_pretrained(hf_model_path)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "right"
        self.image_processor = self.processor.image_processor
        self.patch_size = int(getattr(self.image_processor, "patch_size", 16))
        self.merge_size = int(getattr(self.image_processor, "merge_size", 2))
        self.buckets = tuple(
            ImageBucket.from_config(info, patch_size=self.patch_size, merge_size=self.merge_size)
            for info in config["models"]
        )
        if not self.buckets:
            raise ValueError("Package config does not define any Vision buckets")


class Qwen4MoeModel(SessionOwner):
    """Run Qwen4-MoE text + optional vision Craft graphs with mmap Q4_0 PLE."""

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

        self.ple: MmapQ4PLELookup | None = None
        self.ple_conv_state: torch.Tensor | None = None
        if config.get("ple_meta_path"):
            self.ple = MmapQ4PLELookup(self.model_dir / config["ple_meta_path"])
            self.ple_conv_shape = tuple(self.prefill.input_shape("ple_conv_in"))
            self.ple_conv_state = torch.zeros(self.ple_conv_shape, dtype=torch.float16)

        generation_path = tokenizer_dir / "generation_config.json"
        eos_ids = json.loads(generation_path.read_text()).get("eos_token_id") if generation_path.exists() else None
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        self.eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple, set)) else [eos_ids]) - {None}

        self.processor = None
        self.dynamic_vision_config = None
        self.dynamic_vision_session: HmSession | None = None
        if "dynamic_vision" in config:
            self.processor = _Qwen4VLImageProcessor(self.model_dir, config)
            self.dynamic_vision_config = config["dynamic_vision"]
            self.dynamic_vision_session = self.open_session(
                self.model_dir / self.dynamic_vision_config["hmm_vision_path"],
                ports_path=self.model_dir / self.dynamic_vision_config["ports_path"],
            )
        logger.info(
            "Loaded %s from %s in %.2fs",
            self.__class__.__name__,
            self.model_dir,
            time.perf_counter() - load_start,
        )

    def preprocess_prompt(self, prompt: str, *, enable_thinking: bool = False) -> torch.Tensor:
        kwargs = {"enable_thinking": enable_thinking} if isinstance(self.tokenizer, PreTrainedTokenizerBase) else {}
        encoded = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            **kwargs,
        )
        return encoded["input_ids"]

    def reset_state(self) -> None:
        self.prefill.reset_caches()
        self.prefill.bind_shared_caches(self.decode)
        if self.ple is not None:
            self.ple.reset()
            self.ple_conv_state = torch.zeros(self.ple_conv_shape, dtype=torch.float16)

    @torch.inference_mode()
    def generate(
        self,
        prompt: str | None = None,
        max_new_tokens: int = 128,
        *,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        enable_thinking: bool = False,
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
        if inputs_embeds is None:
            if input_ids is None:
                if prompt is None:
                    raise ValueError("Pass prompt, input_ids, or inputs_embeds")
                input_ids = self.preprocess_prompt(prompt, enable_thinking=enable_thinking)
            embeddings = F.embedding(input_ids, self.embedding_weight)
        else:
            embeddings = inputs_embeds
            if input_ids is None and self.ple is not None:
                raise ValueError("Qwen4MoeModel requires input_ids alongside inputs_embeds for PLE lookup")

        input_length = int(embeddings.shape[1])
        limit = generation.token_limit(input_length, self.context_length)
        sampler = generation.make_sampler()

        if position_ids is None:
            position_ids = torch.arange(input_length, dtype=torch.int32).expand(3, 1, -1)
        position_ids = position_ids.to(torch.int32)
        next_position = int(position_ids.max()) + 1

        self.reset_state()
        token_offsets = torch.arange(self.prefill_length)[None, :]
        start = time.perf_counter()
        logits = None
        req_outputs = ("logits", "ple_conv_out") if self.ple is not None else ("logits",)

        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            pad = self.prefill_length - current_length
            positions = F.pad(position_ids[:, :, past_length : past_length + current_length], (0, pad))
            inputs: dict[str, torch.Tensor] = {
                "hidden": F.pad(chunk, (0, 0, 0, pad)),
                "time_position_ids": positions[0, 0],
                "height_position_ids": positions[1, 0],
                "width_position_ids": positions[2, 0],
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([current_length], dtype=torch.int32),
                "linear_mask": (token_offsets < current_length).half(),
            }
            if self.ple is not None:
                chunk_ids = input_ids[:, past_length : past_length + current_length]
                ple_emb = self.ple.lookup(chunk_ids)
                inputs["ple_embedding"] = F.pad(ple_emb, (0, 0, 0, pad))
                inputs["ple_conv_in"] = self.ple_conv_state
            out = self.prefill.run_named(inputs, outputs=req_outputs)
            logits = out["logits"]
            if self.ple is not None:
                self.ple_conv_state = out["ple_conv_out"].to(torch.float16).contiguous()
        prefill_seconds = time.perf_counter() - start

        def decode_step(token_id: int, past_length: int) -> torch.Tensor:
            tok = torch.tensor([[token_id]], dtype=torch.long)
            token_embeddings = F.embedding(tok, self.embedding_weight)
            positions = torch.full(
                (3, 1, 1),
                next_position + past_length - input_length,
                dtype=torch.int32,
            )
            inputs: dict[str, torch.Tensor] = {
                "hidden": token_embeddings,
                "time_position_ids": positions[0, 0],
                "height_position_ids": positions[1, 0],
                "width_position_ids": positions[2, 0],
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([1], dtype=torch.int32),
                "linear_mask": torch.ones((1, 1), dtype=torch.float16),
            }
            if self.ple is not None:
                inputs["ple_embedding"] = self.ple.lookup(tok)
                inputs["ple_conv_in"] = self.ple_conv_state
            out = self.decode.run_named(inputs, outputs=req_outputs)
            if self.ple is not None:
                self.ple_conv_state = out["ple_conv_out"].to(torch.float16).contiguous()
            return out["logits"]

        decode_start = time.perf_counter()
        generated_ids = generate_tokens(
            logits,
            input_length=input_length,
            limit=limit,
            eos_ids=self.eos_ids,
            decode_step=decode_step,
            sampler=sampler,
            prompt_ids=input_ids,
        )
        decode_seconds = time.perf_counter() - decode_start
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        return text, {
            "prompt_tokens": input_length,
            "generated_tokens": len(generated_ids),
            "prefill_seconds": prefill_seconds,
            "decode_seconds": decode_seconds,
            "total_seconds": time.perf_counter() - total_start,
            "tokens_per_second": len(generated_ids) / decode_seconds if decode_seconds > 0 else 0.0,
        }

    @torch.inference_mode()
    def generate_images(
        self,
        image_paths: list[str | Path],
        prompt: str,
        max_new_tokens: int = 128,
        *,
        enable_thinking: bool = False,
        **generation_kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        if self.processor is None or self.dynamic_vision_session is None or self.dynamic_vision_config is None:
            raise ValueError("This Qwen4-MoE package does not include a vision encoder")
        content = [{"type": "image", "image": str(p)} for p in image_paths] + [{"type": "text", "text": prompt}]
        chat_text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        vision_start = time.perf_counter()
        processed = self.processor.process_images(image_paths, chat_text)
        input_ids = processed["input_ids"]
        grid_thw = processed["image_grid_thw"]
        pixel_values = processed["pixel_values"]
        embeddings = F.embedding(input_ids, self.embedding_weight)

        head_dim, aligned_head_dim = resolve_qwen_vision_head_dims(self.config)
        image_embeds = run_dynamic_vision(
            self.dynamic_vision_session,
            self.dynamic_vision_config,
            pixel_values=pixel_values,
            grid_thw=grid_thw,
            build_inputs_fn=lambda pv, g: build_dynamic_qwen_vision_inputs(
                pv,
                g,
                self.dynamic_vision_config,
                spatial_merge_size=int(self.config["spatial_merge_size"]),
                head_dim=head_dim,
                aligned_head_dim=aligned_head_dim,
            ),
        )
        spans = find_image_token_spans(input_ids[0], int(self.config["image_token_id"]))
        cursor = 0
        for start_idx, end_idx in spans:
            span_len = end_idx - start_idx
            embeddings[0, start_idx:end_idx] = image_embeds[cursor : cursor + span_len].to(embeddings.dtype)
            cursor += span_len
        position_ids, _ = get_mrope_position_ids(
            input_ids,
            grid_thw,
            image_token_id=int(self.config["image_token_id"]),
            vision_start_token_id=int(self.config["vision_start_token_id"]),
            spatial_merge_size=int(self.config["spatial_merge_size"]),
        )
        vision_seconds = time.perf_counter() - vision_start
        text, stats = self.generate(
            input_ids=input_ids,
            inputs_embeds=embeddings,
            position_ids=position_ids,
            max_new_tokens=max_new_tokens,
            **generation_kwargs,
        )
        stats["vision_seconds"] = vision_seconds
        return text, stats
