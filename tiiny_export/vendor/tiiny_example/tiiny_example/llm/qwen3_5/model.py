"""Qwen3.5 dense/MoE text and image inference with hybrid-attention graphs."""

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
    HmSession,
    install_weight_packages,
    load_session,
    load_tcim,
)
from tiiny_example.common.vision import (
    build_dynamic_qwen_vision_inputs,
    is_dynamic_vision_config,
    resolve_qwen_vision_head_dims,
    run_dynamic_vision,
)
from tiiny_example.llm.qwen3_vl.image_processor import Qwen3VLImageProcessor
from tiiny_example.llm.qwen3_vl.rope import (
    find_image_token_spans,
    get_mrope_position_ids,
)
from tiiny_example.llm.qwen3_vl.vision_inputs import (
    build_vision_inputs,
    compact_vision_output,
)
from tiiny_example.llm.special_tokenizers.tokenizer_utils import (
    build_tokenizer_from_dir,
)


logger = get_logger(__name__)


class Qwen3_5Model:
    """Run Qwen3.5 text graphs, plus the optional vision encoder."""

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
            self.input_names = list(self.prefill.logical_input_names)
            self.has_position_ids = "time_ids" in self.input_names or "time_position_ids" in self.input_names
            self.cache_names = list(self.prefill.cache_names)
            self.state_pairs = {}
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
            self.input_names = [self.prefill.get_input_name(i) for i in range(self.prefill.get_num_inputs())]
            self.has_position_ids = "time_position_ids" in self.input_names
            self.cache_names = [
                name
                for name in self.input_names
                if re.fullmatch(
                    r"(?:model_layers_\d+_self_attn_[kv]cache_input|past_(?:key|value)_cache_\d+)",
                    name,
                )
            ]
            self.state_pairs = {}
            output_names = self.prefill.output_names
            for name in self.input_names:
                match = re.fullmatch(r"past_(conv_cache|recurrent_state)_(\d+)", name)
                if match is None:
                    continue
                output = f"{match[1]}_out_{match[2]}"
                if match[1] == "conv_cache" and output not in output_names:
                    raise ValueError(f"Missing convolution cache output: {output}")
                self.state_pairs[name] = output

            self.decode = load_session(
                decode_path,
                self.weight_manager,
                ports_path=decode_ports,
                dummy_inputs=self.cache_names + list(self.state_pairs),
                tcim=tcim,
            )
            if self.decode.get_input_shape(0)[1] != 1:
                raise ValueError("The decode graph must accept one token")
            self._bind_shared_buffers()

        tokenizer_dir = self.model_dir / config["tokenizer_dir"]
        self.tokenizer = build_tokenizer_from_dir(tokenizer_dir)
        embedding_path = self.model_dir / config["embedding_path"]
        self.embedding_weight = load_file(str(embedding_path))["weight"].to(torch.float16).contiguous()

        generation_path = tokenizer_dir / "generation_config.json"
        eos_ids = json.loads(generation_path.read_text()).get("eos_token_id") if generation_path.exists() else None
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        self.eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple, set)) else [eos_ids]) - {None}

        self.processor = None
        self.dynamic_vision_config = None
        self.dynamic_vision_session: HmSession | None = None
        self.vision_sessions: dict[tuple[int, int], HmSession] | None = None
        if "models" in config:
            self.processor = Qwen3VLImageProcessor(self.model_dir, config)
            if is_dynamic_vision_config(config):
                self.dynamic_vision_config = config["dynamic_vision"]
                dyn_ports = (
                    self.model_dir / self.dynamic_vision_config["ports_path"]
                    if self.dynamic_vision_config.get("ports_path")
                    else None
                )
                self.dynamic_vision_session = load_session(
                    self.model_dir / self.dynamic_vision_config["hmm_vision_path"],
                    self.weight_manager,
                    ports_path=dyn_ports,
                    tcim=tcim,
                )
            else:
                # Stripped buckets reuse the weights of the first one, so load in config order.
                self.vision_sessions = {
                    (int(info["image_width"]), int(info["image_height"])): load_session(
                        self.model_dir / info["hmm_vision_path"],
                        self.weight_manager,
                        tcim=tcim,
                    )
                    for info in config["models"]
                }
        logger.info(
            "Loaded %s from %s in %.2fs",
            self.__class__.__name__,
            self.model_dir,
            time.perf_counter() - load_start,
        )

    def _bind_shared_buffers(self):
        if isinstance(self.prefill, CraftSession):
            self.prefill.bind_shared_caches(self.decode)
            return
        for name in self.cache_names + list(self.state_pairs):
            buffer = self.prefill.model.get_dev_input(name)
            self.decode.set_runtime_input(name, buffer)
            if name in self.state_pairs:
                # A fused prefill updates the recurrent state input in place.
                output = self.state_pairs[name]
                for session in (self.prefill, self.decode):
                    if output in session.output_names and hasattr(session.model, "set_dev_output"):
                        session.model.set_dev_output(output, buffer)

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

    def reset_state(self):
        if isinstance(self.prefill, CraftSession):
            self.prefill.reset_caches()
            self.prefill.bind_shared_caches(self.decode)
            return
        for name in self.state_pairs:
            shape = self.prefill.model.get_input_info(name).shape
            self.prefill.model.set_input(name, np.zeros(shape, dtype=np.float16))
        self._bind_shared_buffers()

    @torch.inference_mode()
    def generate(
        self,
        prompt: str | None = None,
        max_new_tokens: int = 128,
        *,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
    ) -> tuple[str, dict[str, Any]]:
        """Generate from a prompt, or from embeddings plus M-RoPE positions for images."""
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

        # For text all three M-RoPE axes advance together; images supply their own ids.
        if position_ids is None:
            position_ids = torch.arange(input_length, dtype=torch.int32).expand(3, 1, -1)
        position_ids = position_ids.to(torch.int32)
        # Legacy text-only packages expose no M-RoPE inputs.
        position_rows = 3 if self.has_position_ids else 0
        next_position = int(position_ids.max()) + 1

        self.reset_state()
        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            pad = self.prefill_length - current_length
            positions = F.pad(position_ids[:, :, past_length : past_length + current_length], (0, pad))
            valid = np.zeros((1, self.prefill_length), dtype=np.float16)
            valid[:, :current_length] = 1
            logits = self.prefill.forward(
                [
                    F.pad(chunk, (0, 0, 0, pad)),
                    *positions[:position_rows, 0],
                    np.array([past_length], dtype=np.int32),
                    np.array([current_length], dtype=np.int32),
                    valid,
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
            positions = torch.full(
                (3, 1, 1),
                next_position + past_length - input_length,
                dtype=torch.int32,
            )
            logits = self.decode.forward(
                [
                    token_embeddings,
                    *positions[:position_rows, 0],
                    np.array([past_length], dtype=np.int32),
                    np.array([1], dtype=np.int32),
                    np.ones((1, 1), dtype=np.float16),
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
        if self.vision_sessions is None and self.dynamic_vision_session is None:
            raise ValueError("This package has no vision graphs")
        total_start = time.perf_counter()
        start = total_start
        logical_images = [self.processor.prepare_image(image) for image in images]
        content = [{"type": "image", "image": item.resized_image} for item in logical_images]
        content.append({"type": "text", "text": prompt})
        encoded = self.processor.prepare_text_inputs(
            [{"role": "user", "content": content}],
            logical_images,
            enable_thinking=False,
        )
        input_ids = encoded["input_ids"]
        embeddings = F.embedding(input_ids, self.embedding_weight)
        spans = find_image_token_spans(input_ids, self.config["image_token_id"])
        if len(spans) != len(logical_images):
            raise ValueError("Image token spans must match the number of images")
        for (begin, end), image in zip(spans, logical_images):
            if self.dynamic_vision_session is not None and self.dynamic_vision_config is not None:
                raw = self.processor.image_processor(images=image.resized_image, return_tensors="pt")
                grid_thw = tuple(int(v) for v in raw["image_grid_thw"][0].tolist())
                head_dim, aligned_dim = resolve_qwen_vision_head_dims(
                    self.config,
                    model_dir=self.model_dir,
                    session=self.dynamic_vision_session,
                )
                dyn_inputs, active_tokens = build_dynamic_qwen_vision_inputs(
                    raw["pixel_values"],
                    grid_thw,
                    patch_capacity=int(self.dynamic_vision_config["patch_capacity"]),
                    num_grid_per_side=image.bucket.num_grid_per_side,
                    head_dim=head_dim,
                    aligned_head_dim=aligned_dim,
                    merge_size=int(self.config.get("spatial_merge_size", 2)),
                )
                features = run_dynamic_vision(
                    self.dynamic_vision_session,
                    dyn_inputs,
                    family="qwen_vl",
                    active_tokens=active_tokens,
                )["image_embeds"]
            else:
                bundle = build_vision_inputs(
                    image.pixel_values,
                    image,
                    image.bucket,
                    num_grid_per_side=image.bucket.num_grid_per_side,
                )
                session = self.vision_sessions[(image.bucket.width, image.bucket.height)]
                features = compact_vision_output(
                    session.forward([bundle.inputs[name] for name in session.input_names])[0],
                    bundle.compact_indices,
                )
            if features.shape[0] != end - begin:
                raise ValueError("Vision output length differs from the image token span")
            if features.shape[-1] != embeddings.shape[-1] or not torch.isfinite(features).all():
                raise ValueError("Vision features must be finite and match the language embedding width")
            embeddings[:, begin:end] = features
        positions = get_mrope_position_ids(
            input_ids,
            encoded.get("image_grid_thw"),
            self.config["image_token_id"],
            self.config["spatial_merge_size"],
        )
        vision_seconds = time.perf_counter() - start
        response, stats = self.generate(
            max_new_tokens=max_new_tokens,
            inputs_embeds=embeddings,
            position_ids=positions,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        stats["vision_seconds"] = vision_seconds
        stats["total_seconds"] = time.perf_counter() - total_start
        return response, stats
