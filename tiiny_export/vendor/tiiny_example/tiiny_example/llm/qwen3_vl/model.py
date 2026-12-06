"""Qwen3-VL dense/MoE text and image inference."""

from __future__ import annotations

import copy
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from transformers import GenerationConfig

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
    decode_stream_delta,
    is_dynamic_vision_config,
    resolve_qwen_vision_head_dims,
    run_dynamic_vision,
    to_token_int,
)

from .image_processor import LogicalImage, Qwen3VLImageProcessor
from .rope import (
    find_image_token_spans,
    get_decode_position_ids,
    get_mrope_position_ids,
)
from .vision_inputs import build_vision_inputs, compact_vision_output


logger = get_logger(__name__)

CACHE_PATTERN = re.compile(r"^model_layers_(\d+)_self_attn_[kv]cache_input$")
VISION_INPUTS = (
    "hidden_states",
    "pos_indices",
    "pos_weights",
    "rotary_pos_ids",
    "attention_mask",
    "valid_patch_mask",
)
VISION_OUTPUTS = (
    "pooler_output",
    "deepstack_features_0",
    "deepstack_features_1",
    "deepstack_features_2",
)


def write_stream_delta(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _last_logits(logits: torch.Tensor, valid_length: int | None = None) -> torch.Tensor:
    """Return the logits of the last valid token."""
    if logits.ndim == 3:
        index = logits.shape[1] - 1 if valid_length is None else min(max(valid_length - 1, 0), logits.shape[1] - 1)
        return logits[:, index, :].squeeze(0)
    if logits.ndim == 2:
        index = logits.shape[0] - 1
        if valid_length is not None and logits.shape[0] > 1:
            index = min(max(valid_length - 1, 0), logits.shape[0] - 1)
        return logits[index]
    if logits.ndim == 1:
        return logits
    raise ValueError(f"Unexpected logits shape {tuple(logits.shape)}")


class Qwen3VLModel:
    """Run a Qwen3-VL package: text graphs, vision buckets and deepstack fusion."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        load_start = time.perf_counter()
        tcim = load_tcim()

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = config = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.image_token_id = int(config["image_token_id"])
        self.spatial_merge_size = int(config["spatial_merge_size"])
        self.context_length = int(config["context_length"])

        logger.debug("Load image processor")
        self.processor = Qwen3VLImageProcessor(self.model_dir, config)
        self.tokenizer = self.processor.tokenizer

        generation_path = self.model_dir / config["hf_model_path"] / "generation_config.json"
        self.generation_config = (
            GenerationConfig(**json.loads(generation_path.read_text(encoding="utf-8")))
            if generation_path.exists()
            else GenerationConfig()
        )

        logger.debug("Load token embedding")
        embedding_path = self.model_dir / config["token_embedding_path"]
        self.token_embedding_weight = load_file(str(embedding_path))["weight"].to(torch.float16).contiguous()
        self.hidden_size = int(self.token_embedding_weight.shape[-1])

        self.weight_manager = tcim.runtime.WeightManager(0) if weight_manager is None else weight_manager
        install_weight_packages(config, self.model_dir, self.weight_manager, tcim=tcim)

        text_prefill_path = self.model_dir / (config.get("prefill_path") or config["models"][0]["hmm_prefill_path"])
        text_decode_path = self.model_dir / (config.get("decode_path") or config["models"][0]["hmm_decode_path"])
        prefill_ports = self.model_dir / config["prefill_ports_path"] if config.get("prefill_ports_path") else None
        decode_ports = self.model_dir / config["decode_ports_path"] if config.get("decode_ports_path") else None

        logger.debug("Load text prefill graph")
        self.text_prefill_llm = load_session(
            text_prefill_path, self.weight_manager, ports_path=prefill_ports, tcim=tcim
        )
        if isinstance(self.text_prefill_llm, CraftSession):
            prefill_names = list(self.text_prefill_llm.logical_input_names)
            self.cache_names = self.text_prefill_llm.cache_names
            self.llm_input_names = prefill_names
            logger.debug("Load text decode graph")
            self.text_decode_llm = load_session(
                text_decode_path,
                self.weight_manager,
                ports_path=decode_ports,
                dummy_all_caches=True,
                tcim=tcim,
            )
            decode_names = list(self.text_decode_llm.logical_input_names)
            if not set(self.llm_input_names).issubset(decode_names):
                raise RuntimeError("The text decode graph does not accept the prefill input names")
            self.text_prefill_llm.bind_shared_caches(self.text_decode_llm)
        else:
            prefill_names = list(self.text_prefill_llm.input_names)
            self.cache_names = tuple(name for name in prefill_names if CACHE_PATTERN.match(name))
            if not self.cache_names:
                raise RuntimeError("The text prefill graph exposes no KV-cache inputs")
            self.llm_input_names = [name for name in prefill_names if name not in self.cache_names]

            logger.debug("Load text decode graph")
            self.text_decode_llm = load_session(
                text_decode_path,
                self.weight_manager,
                ports_path=decode_ports,
                dummy_inputs=self.cache_names,
                tcim=tcim,
            )
            decode_names = list(self.text_decode_llm.input_names)
            if not set(self.llm_input_names).issubset(decode_names) or not set(self.cache_names).issubset(decode_names):
                raise RuntimeError("The text decode graph does not accept the prefill input names")
            for name in self.cache_names:
                self.text_decode_llm.set_runtime_input(name, self.text_prefill_llm.model.get_dev_input(name))

        self.vision_prefill_llm = self.text_prefill_llm
        self.vision_decode_llm = self.text_decode_llm

        self.llm_embed_name = next(
            (name for name in ("input_1", "inputs_embeds") if name in self.llm_input_names),
            None,
        )
        self.llm_past_name = next(
            (name for name in ("valid_length", "past_seq_length") if name in self.llm_input_names),
            None,
        )
        self.llm_current_name = next(
            (name for name in ("current_length", "current_input_length") if name in self.llm_input_names),
            None,
        )
        expected_names = {
            self.llm_embed_name,
            self.llm_past_name,
            self.llm_current_name,
            "time_position_ids",
            "height_position_ids",
            "width_position_ids",
            "deepstack_image_embeds_0",
            "deepstack_image_embeds_1",
            "deepstack_image_embeds_2",
        }
        if None in expected_names or set(self.llm_input_names) != expected_names:
            raise RuntimeError(f"Unexpected LLM graph inputs: {self.llm_input_names}")

        embed_shape = self.text_prefill_llm.input_shape(self.llm_embed_name)
        self.prefill_length = int(embed_shape[1])
        if self.text_decode_llm.input_shape(self.llm_embed_name)[1] != 1:
            raise RuntimeError("The text decode graph must accept one token")
        output_names = (
            self.text_prefill_llm.logical_output_names
            if isinstance(self.text_prefill_llm, CraftSession)
            else self.text_prefill_llm.output_names
        )
        if "logits" not in output_names:
            raise RuntimeError("The text prefill graph has no logits output")
        self.logits_index = output_names.index("logits")

        logger.debug("Load vision buckets")
        self.dynamic_vision_config = config.get("dynamic_vision") if is_dynamic_vision_config(config) else None
        self.dynamic_vision_session: HmSession | None = None
        self.vision_sessions: dict[tuple[int, int], HmSession] = {}
        if self.dynamic_vision_config is not None:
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
            for bucket in self.processor.buckets:
                info = next(
                    (
                        item
                        for item in config["models"]
                        if int(item["image_width"]) == bucket.width and int(item["image_height"]) == bucket.height
                    ),
                    None,
                )
                if info is None:
                    raise KeyError(f"No vision graph configured for {bucket.width}x{bucket.height}")
                vision_ports = self.model_dir / info["vision_ports_path"] if info.get("vision_ports_path") else None
                session = load_session(
                    self.model_dir / info["hmm_vision_path"],
                    self.weight_manager,
                    ports_path=vision_ports,
                    tcim=tcim,
                )
                if isinstance(session, CraftSession):
                    names = list(session.logical_input_names)
                    outputs = list(session.logical_output_names)
                    patch_cap = session.input_shape("hidden_states")[0]
                else:
                    names = list(session.input_names)
                    outputs = list(session.output_names)
                    patch_cap = session.get_input_shape(names.index("hidden_states"))[0]
                if set(names) != set(VISION_INPUTS) or not set(VISION_OUTPUTS).issubset(outputs):
                    raise RuntimeError(f"Vision graph contract mismatch for {bucket.width}x{bucket.height}")
                if patch_cap != bucket.max_patch_tokens:
                    raise RuntimeError(f"Vision bucket {bucket.width}x{bucket.height} has an unexpected patch capacity")
                self.vision_sessions[(bucket.width, bucket.height)] = session

        eos_ids: set[int] = set()
        for value in (
            getattr(self.tokenizer, "eos_token_id", None),
            getattr(self.generation_config, "eos_token_id", None),
            config.get("eos_token_ids"),
        ):
            if value is None:
                continue
            eos_ids.update(int(token_id) for token_id in (value if isinstance(value, (list, tuple, set)) else [value]))
        self.eos_token_ids = eos_ids
        logger.info(
            "Loaded %s from %s in %.2fs",
            self.__class__.__name__,
            self.model_dir,
            time.perf_counter() - load_start,
        )

    def _run(
        self,
        session: HmSession,
        embeddings: torch.Tensor,
        position_ids: torch.Tensor,
        past_length: int,
        current_length: int,
        deepstack: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        if position_ids.shape != (3, 1, embeddings.shape[1]):
            raise ValueError(f"Expected position ids [3,1,{embeddings.shape[1]}], got {tuple(position_ids.shape)}")
        inputs = {
            self.llm_embed_name: embeddings.to(dtype=torch.float16),
            "time_position_ids": position_ids[0, 0].to(dtype=torch.int32),
            "height_position_ids": position_ids[1, 0].to(dtype=torch.int32),
            "width_position_ids": position_ids[2, 0].to(dtype=torch.int32),
            self.llm_past_name: torch.tensor([past_length], dtype=torch.int32),
            self.llm_current_name: torch.tensor([current_length], dtype=torch.int32),
        }
        for index, value in enumerate(deepstack):
            inputs[f"deepstack_image_embeds_{index}"] = value.to(dtype=torch.float16)
        for name, value in inputs.items():
            session.set_input(name, value.detach().cpu().contiguous())
        session.model.run()
        session.sync()
        return session.output("logits")

    def _prefill(
        self,
        session: HmSession,
        input_embeds: torch.Tensor,
        position_ids: torch.Tensor,
        deepstack_images: list[tuple[int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
    ) -> tuple[torch.Tensor, float, float]:
        sequence_length = input_embeds.shape[1]
        if sequence_length > self.context_length:
            raise ValueError(f"Prompt length {sequence_length} exceeds context length {self.context_length}")
        logits = None
        start = time.time()
        for window_start in range(0, sequence_length, self.prefill_length):
            valid_length = min(self.prefill_length, sequence_length - window_start)
            window_end = window_start + valid_length
            embeddings = input_embeds[:, window_start:window_end]
            positions = position_ids[:, :, window_start:window_end]
            if valid_length < self.prefill_length:
                embeddings = F.pad(embeddings, (0, 0, 0, self.prefill_length - valid_length))
                positions = F.pad(positions, (0, self.prefill_length - valid_length))
            # Deepstack features are scattered into this window, zero elsewhere.
            deepstack = [torch.zeros((1, self.prefill_length, self.hidden_size), dtype=torch.float16) for _ in range(3)]
            for image_start, image_end, features in deepstack_images:
                overlap_start = max(window_start, image_start)
                overlap_end = min(window_end, image_end)
                if overlap_start >= overlap_end:
                    continue
                source_start = overlap_start - image_start
                source_end = overlap_end - image_start
                destination_start = overlap_start - window_start
                destination_end = overlap_end - window_start
                for index in range(3):
                    deepstack[index][:, destination_start:destination_end] = features[index][
                        source_start:source_end
                    ].unsqueeze(0)
            logits = self._run(
                session,
                embeddings,
                positions,
                window_start,
                valid_length,
                (deepstack[0], deepstack[1], deepstack[2]),
            )
            logits = _last_logits(logits, valid_length=valid_length)
        prefill_time = time.time() - start
        return (
            logits,
            prefill_time,
            sequence_length / prefill_time if prefill_time > 0 else 0.0,
        )

    @torch.inference_mode()
    def chat(
        self,
        conversations: list[dict[str, Any]],
        max_new_tokens: int | None = 128,
        sampler: Sampler | None = None,
        stream_callback: Callable[[str], None] | None = write_stream_delta,
        *,
        tools: list[dict[str, Any]] | None = None,
        stop: str | list[str] | None = None,
        max_out_len: int | None = None,
    ) -> tuple[str, dict[str, Any]]:
        if max_out_len is not None:
            max_new_tokens = max_out_len
        if max_new_tokens is not None and not isinstance(max_new_tokens, int):
            raise TypeError("max_new_tokens must be an integer or None")
        if max_new_tokens is not None and max_new_tokens < -1:
            raise ValueError(f"max_new_tokens must be >= -1, got {max_new_tokens}")
        if max_new_tokens == 0:
            return "", {
                "prompt_tokens": 0,
                "generated_tokens": 0,
                "prefill_seconds": 0.0,
                "decode_seconds": 0.0,
                "prefill_tps": 0.0,
                "decode_tps": 0.0,
                "vision_seconds": 0.0,
                "total_seconds": 0.0,
            }

        stop_texts = [] if stop is None else ([stop] if isinstance(stop, str) else list(stop))
        if any(not isinstance(text, str) or not text for text in stop_texts):
            raise ValueError("stop strings must be non-empty strings")

        if sampler is None:
            generation = self.generation_config
            temperature = getattr(generation, "temperature", None)
            if getattr(generation, "do_sample", None) is False or temperature is None or temperature <= 0:
                sampler = Sampler(temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0)
            else:
                top_k = getattr(generation, "top_k", None)
                top_p = getattr(generation, "top_p", None)
                repetition_penalty = getattr(generation, "repetition_penalty", None)
                top_p = float(top_p) if top_p is not None else 1.0
                sampler = Sampler(
                    temperature=float(temperature),
                    top_k=max(0, int(top_k)) if top_k is not None else 0,
                    top_p=top_p if 0 < top_p <= 1 else 1.0,
                    repetition_penalty=float(repetition_penalty)
                    if repetition_penalty and repetition_penalty > 0
                    else 1.0,
                )
        if hasattr(sampler, "reset"):
            sampler.reset()

        total_start_time = time.time()
        image_encode_time = 0.0
        messages = copy.deepcopy(conversations)
        logical_images: list[LogicalImage] = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if item.get("type") != "image":
                    continue
                image = item.get("image")
                if not isinstance(image, Image.Image):
                    raise TypeError("Runtime demo expects image content to be a PIL.Image.Image")
                logical_image = self.processor.prepare_image(image)
                item["image"] = logical_image.resized_image
                logical_images.append(logical_image)

        processed = self.processor.prepare_text_inputs(messages, logical_images, tools=tools)
        input_ids = torch.as_tensor(processed["input_ids"], dtype=torch.long)
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"Only batch size 1 is supported, got input_ids.shape={tuple(input_ids.shape)}")
        input_ids = input_ids.cpu()
        input_seq_len = input_ids.shape[1]
        if input_seq_len >= self.context_length:
            raise ValueError(
                f"Prompt length {input_seq_len} leaves no room within context length {self.context_length}"
            )

        available_tokens = self.context_length - input_seq_len
        if max_new_tokens is None or max_new_tokens == -1:
            max_new_tokens = available_tokens
            logger.info("Max new tokens not set, using available length: %d", max_new_tokens)
        elif max_new_tokens > available_tokens:
            logger.warning(
                "Requested max new tokens %d exceeds available output tokens %d; limiting it",
                max_new_tokens,
                available_tokens,
            )
            max_new_tokens = available_tokens
        generated_ids = torch.empty(1, input_seq_len + max_new_tokens + 1, dtype=torch.long)
        generated_ids[:, :input_seq_len] = input_ids

        input_embeds = F.embedding(input_ids, self.token_embedding_weight).to(dtype=torch.float16)
        image_grid = (
            torch.tensor([image.grid_thw for image in logical_images], dtype=torch.long) if logical_images else None
        )
        image_spans = find_image_token_spans(input_ids[0], self.image_token_id)
        if len(image_spans) != len(logical_images):
            raise ValueError(f"Found {len(image_spans)} image token spans for {len(logical_images)} images")
        position_ids = get_mrope_position_ids(
            input_ids,
            image_grid,
            self.image_token_id,
            self.spatial_merge_size,
        )

        deepstack_images: list[tuple[int, int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
        for logical_image, (image_start, image_end) in zip(logical_images, image_spans):
            if image_end - image_start != logical_image.image_tokens:
                raise ValueError(
                    f"Image span length {image_end - image_start} does not match "
                    f"logical token count {logical_image.image_tokens}"
                )
            if self.dynamic_vision_session is not None and self.dynamic_vision_config is not None:
                raw = self.processor.image_processor(images=logical_image.resized_image, return_tensors="pt")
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
                    num_grid_per_side=logical_image.bucket.num_grid_per_side,
                    head_dim=head_dim,
                    aligned_head_dim=aligned_dim,
                    merge_size=self.spatial_merge_size,
                )
                vision_start = time.time()
                outputs = run_dynamic_vision(
                    self.dynamic_vision_session,
                    dyn_inputs,
                    family="qwen_vl",
                    active_tokens=active_tokens,
                )
                image_encode_time += time.time() - vision_start
                image_embeds = outputs["image_embeds"]
                deepstack = tuple(outputs.get(f"deepstack_{idx}", torch.zeros_like(image_embeds)) for idx in range(3))
            else:
                bundle = build_vision_inputs(
                    logical_image.pixel_values,
                    logical_image,
                    logical_image.bucket,
                    num_grid_per_side=logical_image.bucket.num_grid_per_side,
                )
                session = self.vision_sessions[(logical_image.bucket.width, logical_image.bucket.height)]
                vision_start = time.time()
                if isinstance(session, CraftSession):
                    raw_outputs = session.run_named(bundle.inputs)
                    image_encode_time += time.time() - vision_start
                    image_embeds = compact_vision_output(
                        raw_outputs["pooler_output"],
                        bundle.compact_indices,
                    )
                    deepstack = tuple(
                        compact_vision_output(
                            raw_outputs[f"deepstack_features_{index}"],
                            bundle.compact_indices,
                        )
                        for index in range(3)
                    )
                else:
                    session.forward_async([bundle.inputs[name] for name in session.input_names])
                    session.sync()
                    image_encode_time += time.time() - vision_start
                    output_names = session.output_names
                    image_embeds = compact_vision_output(
                        session.get_output(output_names.index("pooler_output")),
                        bundle.compact_indices,
                    )
                    deepstack = tuple(
                        compact_vision_output(
                            session.get_output(output_names.index(f"deepstack_features_{index}")),
                            bundle.compact_indices,
                        )
                        for index in range(3)
                    )
            if image_embeds.shape[0] != logical_image.image_tokens:
                raise ValueError(
                    f"Vision returned {image_embeds.shape[0]} image tokens, expected {logical_image.image_tokens}"
                )
            input_embeds[:, image_start:image_end] = image_embeds.unsqueeze(0).to(dtype=torch.float16)
            deepstack_images.append((image_start, image_end, deepstack))

        logger.debug("Prefill with %s embedding", "vision" if logical_images else "text")
        logits, prefill_time, prefill_tokens_per_sec = self._prefill(
            self.vision_prefill_llm if logical_images else self.text_prefill_llm,
            input_embeds,
            position_ids,
            deepstack_images,
        )

        sampler_start = time.time()
        first_token = to_token_int(sampler(logits, input_ids))
        sampler_time = time.time() - sampler_start
        generated_ids[:, input_seq_len] = first_token
        decode_token_ids = [first_token]
        emitted_text = ""
        first_delta, emitted_text = decode_stream_delta(self.processor, decode_token_ids, emitted_text)
        accumulated_text = emitted_text
        stop_reached = any(text in accumulated_text for text in stop_texts)
        if stream_callback is not None and first_delta and not stop_reached:
            stream_callback(first_delta)

        decode_time = 0.0
        decode_tokens_per_sec = 0.0
        generated: list[int] = []
        if first_token not in self.eos_token_ids and not stop_reached:
            logger.debug("Decode with %s embedding", "vision" if logical_images else "text")
            decode_session = self.vision_decode_llm if logical_images else self.text_decode_llm
            token_id = first_token
            decode_tokens = 0
            decode_start = time.time()
            for past_length in range(input_seq_len, input_seq_len + max_new_tokens - 1):
                decode_tokens += 1
                token_embedding = F.embedding(
                    torch.tensor([[token_id]], dtype=torch.long),
                    self.token_embedding_weight,
                ).to(dtype=torch.float16)
                zero_deepstack = tuple(torch.zeros((1, 1, self.hidden_size), dtype=torch.float16) for _ in range(3))
                logits = self._run(
                    decode_session,
                    token_embedding,
                    get_decode_position_ids(position_ids, past_length - input_seq_len + 1),
                    past_length,
                    1,
                    zero_deepstack,
                )
                logits = _last_logits(logits)
                sampler_start = time.time()
                next_token = sampler(logits, generated_ids[:, : past_length + 1])
                sampler_time += time.time() - sampler_start
                token_id = to_token_int(next_token)
                if token_id in self.eos_token_ids:
                    break
                generated.append(token_id)
                generated_ids[:, past_length + 1] = token_id
                decode_token_ids.append(token_id)
                delta_text, emitted_text = decode_stream_delta(self.processor, decode_token_ids, emitted_text)
                accumulated_text += delta_text
                if stop_texts and any(text in accumulated_text for text in stop_texts):
                    break
                if stream_callback is not None and delta_text:
                    stream_callback(delta_text)
            decode_time = time.time() - decode_start
            decode_tokens_per_sec = decode_tokens / decode_time if decode_time > 0 else 0.0

        total_seconds = time.time() - total_start_time
        generated_tokens = 0 if first_token in self.eos_token_ids else 1 + len(generated)
        response = self.tokenizer.decode(
            generated_ids[0, input_seq_len : input_seq_len + 1 + len(generated)].tolist(),
            skip_special_tokens=True,
        )
        stats: dict[str, Any] = {
            "prompt_tokens": int(input_seq_len),
            "generated_tokens": generated_tokens,
            "prefill_seconds": prefill_time,
            "decode_seconds": decode_time,
            "prefill_tps": prefill_tokens_per_sec,
            "decode_tps": decode_tokens_per_sec,
            "vision_seconds": image_encode_time,
            "sampler_seconds": sampler_time,
            "total_seconds": total_seconds,
        }
        return response, stats
