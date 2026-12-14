"""Runtime for a MiniCPM-V 4.5 package exported by tiiny-export."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from threading import Lock
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import GenerationConfig

from tiiny_example.common.logging import get_logger
from tiiny_example.common.sampler import Sampler
from tiiny_example.common.vision import (
    build_dynamic_siglip_vision_inputs,
    decode_stream_delta,
    is_dynamic_vision_config,
    log_timing_info,
    patchify_siglip_tile,
    run_dynamic_vision,
    to_token_int,
)

from .image_processor import MiniCPMV4_5ImageProcessor, PreparedPrompt
from .session import (
    CraftSession,
    HmSession,
    install_weight_packages,
    load_hm_session,
    load_session,
    new_weight_manager,
)


logger = get_logger(__name__)

_CACHE_PATTERN = re.compile(r"^model_layers_(\d+)_self_attn_([kv])cache_input$")


class MiniCPMV4_5Model:
    """Run a MiniCPM-V 4.5 Tiiny package on the Tiiny Lite runtime."""

    def __init__(self, model_dir: str | Path, weight_manager: Any | None = None) -> None:
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir).expanduser().resolve()
        self._inference_lock = Lock()
        config_path = self.model_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"MiniCPM package config does not exist: {config_path}")
        with config_path.open("r", encoding="utf-8") as file:
            self.package_config = json.load(file)

        self.model_name = str(self.package_config["model_name"])
        self.context_length = int(self.package_config["context_length"])
        self.image_token_id = int(self.package_config["image_token_id"])
        self.image_token_num = int(self.package_config.get("image_token_num", 64))
        self.processor = MiniCPMV4_5ImageProcessor(self.model_dir, self.package_config)
        self.tokenizer = self.processor.tokenizer

        self._load_generation_config()
        self._load_token_embedding()

        self.weight_manager = new_weight_manager() if weight_manager is None else weight_manager
        install_weight_packages(self.package_config, self.model_dir, self.weight_manager)
        self._load_llm_sessions()
        self._load_vision_session()

        eos_ids = {
            getattr(self.tokenizer, "eos_token_id", None),
            self.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
        }
        configured_eos_ids = getattr(self.generation_config, "eos_token_id", None)
        if isinstance(configured_eos_ids, (list, tuple, set)):
            eos_ids.update(configured_eos_ids)
        elif configured_eos_ids is not None:
            eos_ids.add(configured_eos_ids)
        self.eos_token_ids = {int(token_id) for token_id in eos_ids if token_id is not None}
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.model_dir, time.perf_counter() - t0)

    def _resolve_package_path(self, value: str | Path, description: str) -> Path:
        if value is None or not str(value).strip():
            raise ValueError(f"MiniCPM package config has no path for {description}")
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.model_dir / path
        path = path.resolve()
        if not path.exists():
            raise FileNotFoundError(f"MiniCPM {description} does not exist: {path}")
        return path

    def _load_generation_config(self) -> None:
        model_dir = self._resolve_package_path(
            self.package_config["hf_model_path"],
            "embedded model assets",
        )
        generation_path = model_dir / "generation_config.json"
        if generation_path.is_file():
            with generation_path.open("r", encoding="utf-8") as file:
                self.generation_config = GenerationConfig(**json.load(file))
        else:
            self.generation_config = GenerationConfig()

    def _load_token_embedding(self) -> None:
        embedding_path = self._resolve_package_path(
            self.package_config["token_embedding_path"],
            "token embedding",
        )
        embedding_state = load_file(str(embedding_path), device="cpu")
        if "weight" not in embedding_state:
            raise KeyError(f"Token embedding file has no 'weight' tensor: {embedding_path}")
        self.token_embedding_weight = embedding_state["weight"].to(dtype=torch.float16).contiguous()
        if self.token_embedding_weight.ndim != 2:
            raise ValueError(f"MiniCPM token embedding must be rank 2, got {tuple(self.token_embedding_weight.shape)}")
        self.vocab_size = int(self.token_embedding_weight.shape[0])
        self.hidden_size = int(self.token_embedding_weight.shape[-1])
        configured_hidden_size = self.package_config.get("embedding_len")
        if configured_hidden_size is not None and int(configured_hidden_size) != self.hidden_size:
            raise ValueError(
                "MiniCPM embedding width differs between config and token embedding: "
                f"{configured_hidden_size} != {self.hidden_size}"
            )

    def _default_sampler(self) -> Sampler:
        """Build sampling defaults from the packaged generation config."""
        temperature = getattr(self.generation_config, "temperature", None)
        top_k = getattr(self.generation_config, "top_k", None)
        top_p = getattr(self.generation_config, "top_p", None)
        repetition_penalty = getattr(self.generation_config, "repetition_penalty", None)
        if temperature is None:
            temperature = 1.0
        if top_k is None:
            top_k = 0
        if top_p is None:
            top_p = 1.0
        if repetition_penalty is None:
            repetition_penalty = 1.0
        if getattr(self.generation_config, "do_sample", True) is False:
            temperature = 1.0
            top_k = 0
            top_p = 1.0
        return Sampler(
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            repetition_penalty=float(repetition_penalty),
        )

    @staticmethod
    def _cache_sort_key(name: str) -> tuple[int, int]:
        match = _CACHE_PATTERN.match(name)
        if match is None:
            return (2**31 - 1, 2**31 - 1)
        return int(match.group(1)), 0 if match.group(2) == "k" else 1

    @staticmethod
    def _resolve_name(session: HmSession, *names: str) -> str:
        for name in names:
            if session.has_input(name):
                return name
        raise RuntimeError(f"None of {names!r} exists in HMM inputs {session.input_names}")

    @staticmethod
    def _resolve_output_name(session: HmSession, *names: str) -> str:
        for name in names:
            if session.has_output(name):
                return name
        raise RuntimeError(f"None of {names!r} exists in HMM outputs {session.output_names}")

    @staticmethod
    def _require_shape(session: HmSession, name: str, expected: tuple[int, ...], description: str) -> None:
        actual = tuple(int(value) for value in session.input_shape(name))
        if actual != expected:
            raise RuntimeError(f"{description} shape is {actual}, expected {expected}")

    @staticmethod
    def _require_dtype(session: HmSession, name: str, expected: np.dtype, description: str) -> None:
        actual = session.input_dtype(name)
        if actual != np.dtype(expected):
            raise RuntimeError(f"{description} dtype is {actual}, expected {np.dtype(expected)}")

    @staticmethod
    def _require_output_shape(
        session: HmSession,
        name: str,
        expected: tuple[int, ...],
        description: str,
    ) -> None:
        actual = tuple(int(value) for value in session.output_shape(name))
        if actual != expected:
            raise RuntimeError(f"{description} shape is {actual}, expected {expected}")

    @staticmethod
    def _require_output_dtype(
        session: HmSession,
        name: str,
        expected: np.dtype,
        description: str,
    ) -> None:
        actual = session.output_dtype(name)
        if actual != np.dtype(expected):
            raise RuntimeError(f"{description} dtype is {actual}, expected {np.dtype(expected)}")

    def _resolve_llm_names(self, session: HmSession, description: str) -> tuple[str, str, str, str]:
        try:
            return (
                self._resolve_name(session, "inputs_embeds", "input_1", "hidden"),
                self._resolve_name(session, "past_seq_length", "valid_length", "valid"),
                self._resolve_name(session, "current_input_length", "current_length", "current"),
                self._resolve_output_name(session, "logits"),
            )
        except RuntimeError as error:
            raise RuntimeError(f"Invalid {description} LLM I/O contract: {error}") from error

    def _validate_llm_session(
        self,
        session: HmSession,
        description: str,
        embed_name: str,
        past_name: str,
        current_name: str,
        logits_name: str,
        sequence_length: int,
    ) -> None:
        self._require_shape(
            session,
            embed_name,
            (1, sequence_length, self.hidden_size),
            f"{description} embedding input",
        )
        self._require_dtype(session, embed_name, np.float16, f"{description} embedding input")
        self._require_shape(session, past_name, (1,), f"{description} past length input")
        self._require_shape(session, current_name, (1,), f"{description} current length input")
        self._require_dtype(session, past_name, np.int32, f"{description} past length input")
        self._require_dtype(session, current_name, np.int32, f"{description} current length input")

        expected_cache_shape = (1, 8, self.context_length, 128)
        cache_signature: list[tuple[str, tuple[int, ...], str]] = []
        for cache_name in self.cache_names:
            self._require_shape(session, cache_name, expected_cache_shape, f"{description} cache {cache_name}")
            cache_signature.append(
                (cache_name, tuple(session.input_shape(cache_name)), session.input_dtype(cache_name).str)
            )
        previous_cache_signature = getattr(self, "_cache_signature", None)
        if previous_cache_signature is None:
            self._cache_signature = tuple(cache_signature)
        elif tuple(cache_signature) != previous_cache_signature:
            raise RuntimeError(f"{description} cache metadata differs from text prefill cache metadata")

        logits_shape = tuple(int(value) for value in session.output_shape(logits_name))
        if logits_shape not in {
            (1, 1, self.vocab_size),
            (1, sequence_length, self.vocab_size),
        }:
            raise RuntimeError(
                f"{description} logits shape is {logits_shape}, expected "
                f"(1,1,{self.vocab_size}) or (1,{sequence_length},{self.vocab_size})"
            )
        self._require_output_dtype(session, logits_name, np.float16, f"{description} logits")

    def _load_llm_sessions(self) -> None:
        prefill_path = self._resolve_package_path(self.package_config["hmm_text_prefill_llm_path"], "text prefill HMM")
        decode_path = self._resolve_package_path(self.package_config["hmm_text_decode_llm_path"], "text decode HMM")
        vision_prefill_path = self._resolve_package_path(
            self.package_config["hmm_vision_prefill_llm_path"], "Vision prefill LLM HMM"
        )
        vision_decode_path = self._resolve_package_path(
            self.package_config["hmm_vision_decode_llm_path"], "Vision decode LLM HMM"
        )

        logger.info("Load MiniCPM-V 4.5 text prefill HMM")
        prefill_ports = (
            self._resolve_package_path(self.package_config["prefill_ports_path"], "prefill ports")
            if self.package_config.get("prefill_ports_path")
            else None
        )
        decode_ports = (
            self._resolve_package_path(self.package_config["decode_ports_path"], "decode ports")
            if self.package_config.get("decode_ports_path")
            else None
        )
        self.text_prefill_llm = load_session(str(prefill_path), self.weight_manager, ports_path=prefill_ports)
        is_craft = isinstance(self.text_prefill_llm, CraftSession)
        if is_craft:
            self.cache_names = self.text_prefill_llm.cache_names
        else:
            self.cache_names = tuple(
                sorted(
                    (name for name in self.text_prefill_llm.input_names if _CACHE_PATTERN.match(name)),
                    key=self._cache_sort_key,
                )
            )
            expected_layers = int(self.package_config.get("num_llm_layers", 36))
            expected_cache_names = {
                f"model_layers_{layer}_self_attn_{kind}cache_input"
                for layer in range(expected_layers)
                for kind in ("k", "v")
            }
            if set(self.cache_names) != expected_cache_names:
                raise RuntimeError(
                    "MiniCPM LLM cache inputs do not match the configured layer set: "
                    f"got {len(self.cache_names)}, expected {len(expected_cache_names)}"
                )

        self.llm_embed_name, self.llm_past_name, self.llm_current_name, self.llm_logits_name = self._resolve_llm_names(
            self.text_prefill_llm, "text prefill"
        )
        self.prefill_length = int(self.text_prefill_llm.input_shape(self.llm_embed_name)[1])
        if self.prefill_length <= 0:
            raise RuntimeError(f"Invalid MiniCPM prefill sequence length: {self.prefill_length}")
        self._validate_llm_session(
            self.text_prefill_llm,
            "text prefill",
            self.llm_embed_name,
            self.llm_past_name,
            self.llm_current_name,
            self.llm_logits_name,
            self.prefill_length,
        )

        logger.info("Load MiniCPM-V 4.5 text decode HMM")
        self.text_decode_llm = load_session(
            str(decode_path),
            self.weight_manager,
            ports_path=decode_ports,
            dummy_inputs=self.cache_names,
            dummy_all_caches=is_craft,
        )
        self._connect_shared_cache(self.text_decode_llm)

        if os.path.abspath(vision_prefill_path) == os.path.abspath(prefill_path):
            self.vision_prefill_llm = self.text_prefill_llm
        else:
            logger.info("Load MiniCPM-V 4.5 vision prefill HMM")
            self.vision_prefill_llm = load_session(
                str(vision_prefill_path),
                self.weight_manager,
                ports_path=prefill_ports,
                dummy_inputs=self.cache_names,
                dummy_all_caches=is_craft,
            )
            self._connect_shared_cache(self.vision_prefill_llm)

        if os.path.abspath(vision_decode_path) == os.path.abspath(decode_path):
            self.vision_decode_llm = self.text_decode_llm
        else:
            logger.info("Load MiniCPM-V 4.5 vision decode HMM")
            self.vision_decode_llm = load_session(
                str(vision_decode_path),
                self.weight_manager,
                ports_path=decode_ports,
                dummy_inputs=self.cache_names,
                dummy_all_caches=is_craft,
            )
            self._connect_shared_cache(self.vision_decode_llm)

        for session, description, expected_length in (
            (self.text_decode_llm, "text decode", 1),
            (self.vision_prefill_llm, "Vision prefill", self.prefill_length),
            (self.vision_decode_llm, "Vision decode", 1),
        ):
            embed_name, past_name, current_name, logits_name = self._resolve_llm_names(session, description)
            if (embed_name, past_name, current_name, logits_name) != (
                self.llm_embed_name,
                self.llm_past_name,
                self.llm_current_name,
                self.llm_logits_name,
            ):
                raise RuntimeError(f"{description} LLM names differ from text prefill names")
            self._validate_llm_session(
                session,
                description,
                embed_name,
                past_name,
                current_name,
                logits_name,
                expected_length,
            )

    def _load_vision_session(self) -> None:
        self.dynamic_vision_config = (
            self.package_config.get("dynamic_vision") if is_dynamic_vision_config(self.package_config) else None
        )
        if self.dynamic_vision_config is not None:
            vision_path = self._resolve_package_path(
                self.dynamic_vision_config["hmm_vision_path"], "Dynamic Vision HMM"
            )
            ports_path = (
                self._resolve_package_path(self.dynamic_vision_config["ports_path"], "Dynamic Vision ports")
                if self.dynamic_vision_config.get("ports_path")
                else None
            )
            self.vision = load_session(str(vision_path), self.weight_manager, ports_path=ports_path)
            self.vision_sessions = {}
            self.vision_model_entries = {}
            self.vision_output_name = "image_embeds"
            self.vision_input_shape = self.vision.input_shape("pixel_values")
            return

        models = self.package_config.get("models")
        if not isinstance(models, list) or not models:
            raise RuntimeError("MiniCPM-V 4.5 package must contain at least one Vision model entry")

        self.vision_sessions: dict[tuple[int, int], HmSession] = {}
        self.vision_model_entries: dict[tuple[int, int], dict[str, Any]] = {}
        sessions_by_path: dict[Path, HmSession] = {}
        expected_pixel_shape = (1, 3, self.processor.input_height, self.processor.input_width)
        expected_position_shape = (1, self.processor.max_grid_h * self.processor.max_grid_w)
        expected_mask_shape = (1, self.processor.max_grid_h, self.processor.max_grid_w)
        expected_output_shape = (1, self.image_token_num, self.hidden_size)

        for index, model_info in enumerate(models):
            if not isinstance(model_info, dict):
                raise RuntimeError(f"MiniCPM Vision model entry {index} must be an object")
            try:
                key = (int(model_info["image_width"]), int(model_info["image_height"]))
                vision_path = self._resolve_package_path(
                    model_info["hmm_vision_path"], f"Vision HMM for {key[0]}x{key[1]}"
                )
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError(f"Invalid MiniCPM Vision model entry {index}: {error}") from error
            if key in self.vision_sessions:
                raise RuntimeError(f"Duplicate MiniCPM Vision model bucket {key}")

            for field_name, expected in (
                ("vision_input_width", self.processor.input_width),
                ("vision_input_height", self.processor.input_height),
                ("max_patch_tokens", self.processor.max_grid_h * self.processor.max_grid_w),
                ("patch_size", self.processor.patch_size),
                ("max_image_tokens", self.image_token_num),
                ("query_num", self.image_token_num),
            ):
                if field_name in model_info and int(model_info[field_name]) != expected:
                    raise RuntimeError(
                        f"Vision entry {key} field {field_name}={model_info[field_name]} does not match {expected}"
                    )

            if vision_path in sessions_by_path:
                session = sessions_by_path[vision_path]
            else:
                logger.info("Load MiniCPM-V 4.5 Vision HMM for %dx%d", *key)
                session = load_hm_session(str(vision_path), self.weight_manager)
                sessions_by_path[vision_path] = session
            session.require_inputs(("pixel_values", "position_ids", "patch_attention_mask"))
            output_name = self._resolve_output_name(session, "image_embeds")
            self._require_shape(session, "pixel_values", expected_pixel_shape, f"Vision {key} pixel input")
            self._require_shape(session, "position_ids", expected_position_shape, f"Vision {key} position input")
            self._require_shape(session, "patch_attention_mask", expected_mask_shape, f"Vision {key} patch mask")
            self._require_dtype(session, "pixel_values", np.float16, f"Vision {key} pixel input")
            self._require_dtype(session, "position_ids", np.int32, f"Vision {key} position input")
            self._require_dtype(session, "patch_attention_mask", np.float16, f"Vision {key} patch mask")
            self._require_output_shape(session, output_name, expected_output_shape, f"Vision {key} output")
            self._require_output_dtype(session, output_name, np.float16, f"Vision {key} output")
            self.vision_sessions[key] = session
            self.vision_model_entries[key] = model_info

        self.vision = next(iter(self.vision_sessions.values()))
        self.vision_output_name = self._resolve_output_name(self.vision, "image_embeds")
        self.vision_input_shape = self.vision.input_shape("pixel_values")

    def _connect_shared_cache(self, session: HmSession) -> None:
        if isinstance(self.text_prefill_llm, CraftSession) and isinstance(session, CraftSession):
            self.text_prefill_llm.bind_shared_caches(session)
            return
        for name in self.cache_names:
            source = (
                self.text_prefill_llm.model.get_dev_input(name)
                if hasattr(self.text_prefill_llm.model, "get_dev_input")
                else self.text_prefill_llm.model.get_input(name)
            )
            session.set_runtime_input(name, source)

    def _llm_inputs(
        self,
        input_embeds: torch.Tensor,
        past_length: int,
        current_length: int,
    ) -> dict[str, torch.Tensor]:
        return {
            self.llm_embed_name: input_embeds.to(dtype=torch.float16).contiguous(),
            self.llm_past_name: torch.tensor([past_length], dtype=torch.int32),
            self.llm_current_name: torch.tensor([current_length], dtype=torch.int32),
        }

    @staticmethod
    def _last_logits(
        outputs: dict[str, torch.Tensor],
        output_name: str,
        valid_length: int | None = None,
    ) -> torch.Tensor:
        logits = outputs[output_name]
        if logits.ndim == 3:
            sequence_index = -1
            if valid_length is not None and logits.shape[1] > 1:
                if valid_length < 1 or valid_length > logits.shape[1]:
                    raise ValueError(f"Invalid valid_length={valid_length} for logits shape {tuple(logits.shape)}")
                sequence_index = valid_length - 1
            return logits[:, sequence_index, :].squeeze(0)
        if logits.ndim == 2:
            sequence_index = -1
            if valid_length is not None and logits.shape[0] > 1:
                if valid_length < 1 or valid_length > logits.shape[0]:
                    raise ValueError(f"Invalid valid_length={valid_length} for logits shape {tuple(logits.shape)}")
                sequence_index = valid_length - 1
            return logits[sequence_index]
        if logits.ndim == 1:
            return logits
        raise ValueError(f"Unexpected MiniCPM logits shape: {tuple(logits.shape)}")

    def _run_prefill(
        self,
        input_embeds: torch.Tensor,
        *,
        has_images: bool,
    ) -> tuple[torch.Tensor, float, float]:
        """Run fixed-length prefill windows and return logits plus timing."""
        sequence_length = int(input_embeds.shape[1])
        if sequence_length <= 0:
            raise ValueError("Cannot prefill an empty MiniCPM prompt")
        if sequence_length > self.context_length:
            raise ValueError(f"Prompt length {sequence_length} exceeds context length {self.context_length}")

        session = self.vision_prefill_llm if has_images else self.text_prefill_llm
        logits: torch.Tensor | None = None
        prefill_start = time.perf_counter()
        for window_start in range(0, sequence_length, self.prefill_length):
            valid_length = min(self.prefill_length, sequence_length - window_start)
            current_embeds = input_embeds[:, window_start : window_start + valid_length]
            if valid_length < self.prefill_length:
                current_embeds = F.pad(
                    current_embeds,
                    (0, 0, 0, self.prefill_length - valid_length),
                    mode="constant",
                    value=0,
                )
            outputs = session.run_named(
                self._llm_inputs(current_embeds, window_start, valid_length),
                outputs=(self.llm_logits_name,),
            )
            logits = self._last_logits(
                outputs,
                self.llm_logits_name,
                valid_length=valid_length,
            )

        if logits is None:
            raise RuntimeError("MiniCPM prefill produced no logits")
        prefill_time = time.perf_counter() - prefill_start
        prefill_tokens_per_sec = sequence_length / prefill_time if prefill_time > 0 else 0.0
        return logits, prefill_time, prefill_tokens_per_sec

    def _run_vision_tile(self, tile_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.dynamic_vision_config is not None:
            pixels, pos = patchify_siglip_tile(
                tile_inputs["pixel_values"],
                tile_inputs["position_ids"],
                tile_inputs["patch_attention_mask"],
                patch_size=self.processor.patch_size,
            )
            resampler_pos = tile_inputs.get("resampler_pos_embed")
            if resampler_pos is None:
                resampler_pos = torch.zeros((pixels.shape[0], self.hidden_size), dtype=torch.float16)
            dyn_inputs, active = build_dynamic_siglip_vision_inputs(
                pixels,
                pos,
                patch_capacity=int(self.dynamic_vision_config["patch_capacity"]),
                resampler_pos_embed=resampler_pos,
            )
            image_embeds = run_dynamic_vision(
                self.vision,
                dyn_inputs,
                family="siglip_resampler",
                active_tokens=active,
                query_num=self.image_token_num,
            )["image_embeds"]
            if tuple(image_embeds.shape) == (1, self.image_token_num, self.hidden_size):
                image_embeds = image_embeds.squeeze(0)
            return image_embeds.contiguous()

        expected_inputs = {
            "pixel_values": (1, 3, self.processor.input_height, self.processor.input_width),
            "position_ids": (1, self.processor.max_grid_h * self.processor.max_grid_w),
            "patch_attention_mask": (1, self.processor.max_grid_h, self.processor.max_grid_w),
        }
        for name, expected_shape in expected_inputs.items():
            if name not in tile_inputs:
                raise ValueError(f"Vision tile is missing input {name!r}")
            value = tile_inputs[name]
            if tuple(value.shape) != expected_shape:
                raise ValueError(f"Vision tile input {name} has shape {tuple(value.shape)}, expected {expected_shape}")
            expected_dtype = torch.int32 if name == "position_ids" else torch.float16
            if value.dtype != expected_dtype:
                raise ValueError(f"Vision tile input {name} has dtype {value.dtype}, expected {expected_dtype}")
        outputs = self.vision.run_named(tile_inputs, outputs=(self.vision_output_name,))
        image_embeds = outputs[self.vision_output_name]
        if image_embeds.dtype != torch.float16:
            raise ValueError(f"Vision output has dtype {image_embeds.dtype}, expected {torch.float16}")
        if tuple(image_embeds.shape) == (1, self.image_token_num, self.hidden_size):
            image_embeds = image_embeds.squeeze(0)
        elif tuple(image_embeds.shape) != (self.image_token_num, self.hidden_size):
            raise ValueError(f"Unexpected MiniCPM Vision output shape: {tuple(image_embeds.shape)}")
        return image_embeds.contiguous()

    def _run_decode(
        self,
        input_ids: torch.Tensor,
        first_token: int,
        max_out_len: int,
        sampler: Sampler,
        stream_callback: Callable[[str], None] | None,
        *,
        has_images: bool,
    ) -> tuple[list[int], float, float, float]:
        """Decode tokens and return generated ids plus timing statistics."""
        generated = [first_token]
        session = self.vision_decode_llm if has_images else self.text_decode_llm
        emitted_text = ""
        decode_start = time.perf_counter()
        decode_tokens = 0
        sampler_time = 0.0

        if first_token in self.eos_token_ids:
            return generated, 0.0, 0.0, 0.0

        if stream_callback is not None:
            delta, emitted_text = decode_stream_delta(
                self.processor,
                generated,
                emitted_text,
            )
            if delta:
                stream_callback(delta)

        token_id = first_token
        for step in range(1, max_out_len):
            decode_tokens += 1
            current_length = int(input_ids.shape[1]) + step - 1
            token_embedding = F.embedding(
                torch.tensor([[token_id]], dtype=torch.long),
                self.token_embedding_weight,
            ).to(dtype=torch.float16)
            outputs = session.run_named(
                self._llm_inputs(token_embedding, current_length, 1),
                outputs=(self.llm_logits_name,),
            )
            logits = self._last_logits(outputs, self.llm_logits_name)
            sampler_start = time.perf_counter()
            next_token = to_token_int(sampler(logits, input_ids))
            sampler_time += time.perf_counter() - sampler_start
            if next_token in self.eos_token_ids:
                break

            generated.append(next_token)
            if stream_callback is not None:
                delta, emitted_text = decode_stream_delta(
                    self.processor,
                    generated,
                    emitted_text,
                )
                if delta:
                    stream_callback(delta)
            token_id = next_token

        decode_time = time.perf_counter() - decode_start if decode_tokens else 0.0
        decode_tokens_per_sec = decode_tokens / decode_time if decode_time > 0 else 0.0
        return generated, decode_time, decode_tokens_per_sec, sampler_time

    @staticmethod
    def _normalise_chat_arguments(
        conversations: list[dict[str, Any]] | None,
        image: Any,
        msgs: list[dict[str, Any]] | str | None,
    ) -> list[dict[str, Any]]:
        if conversations is not None:
            if msgs is not None or image is not None:
                raise ValueError("Use conversations or image/msgs, not both")
            return conversations
        if msgs is None:
            raise ValueError("MiniCPM chat requires conversations or msgs")
        if isinstance(msgs, str):
            msgs = json.loads(msgs)
        result = [dict(message) for message in msgs]
        if image is not None:
            if not result:
                raise ValueError("msgs is empty")
            target_index = next(
                (index for index, message in enumerate(result) if message.get("role") == "user"),
                0,
            )
            first_content = result[target_index].get("content", "")
            image_item = {"type": "image", "image": image}
            if isinstance(first_content, str):
                result[target_index]["content"] = [image_item, first_content]
            elif isinstance(first_content, list):
                result[target_index]["content"] = [image_item, *first_content]
            else:
                raise ValueError("The target message content cannot accept an image")
        return result

    @torch.inference_mode()
    def _chat(
        self,
        conversations: list[dict[str, Any]] | None = None,
        max_out_len: int = 128,
        sampler: Sampler | None = None,
        stream_callback: Callable[[str], None] | None = None,
        *,
        image: Any = None,
        msgs: list[dict[str, Any]] | str | None = None,
        enable_thinking: bool = False,
    ) -> str:
        """Generate a response for one MiniCPM text or image conversation."""
        total_start_time = time.perf_counter()
        if max_out_len < 0:
            raise ValueError(f"max_out_len must be non-negative, got {max_out_len}")
        if max_out_len == 0:
            return ""
        thinking_prefix = "<think>\n" if enable_thinking else ""
        if stream_callback is not None and thinking_prefix:
            stream_callback(thinking_prefix)
        if sampler is None:
            sampler = self._default_sampler()
        sampler.reset()

        conversations = self._normalise_chat_arguments(conversations, image, msgs)
        prepared: PreparedPrompt = self.processor.prepare_prompt(
            conversations,
            enable_thinking=enable_thinking,
        )
        input_ids = prepared.input_ids.cpu()
        input_length = int(input_ids.shape[1])
        if input_length >= self.context_length:
            raise ValueError(f"Prompt length {input_length} reaches context length {self.context_length}")
        available_length = self.context_length - input_length
        if max_out_len > available_length:
            logger.warning(
                "Limiting max_out_len from %d to %d to fit context length %d",
                max_out_len,
                available_length,
                self.context_length,
            )
            max_out_len = available_length

        input_embeds = F.embedding(input_ids, self.token_embedding_weight).to(dtype=torch.float16)
        image_encode_time = 0.0
        span_index = 0
        for processed_image in prepared.images:
            for tile in processed_image.tiles:
                tile_inputs = self.processor.build_vision_inputs(tile)
                image_encode_start = time.perf_counter()
                image_embeds = self._run_vision_tile(tile_inputs)
                image_encode_time += time.perf_counter() - image_encode_start
                image_start, image_end = prepared.image_spans[span_index]
                input_embeds[:, image_start:image_end] = image_embeds.unsqueeze(0)
                span_index += 1
        if span_index != len(prepared.image_spans):
            raise RuntimeError("MiniCPM image feature and image span counts do not match")

        has_images = bool(prepared.images)
        if isinstance(self.text_prefill_llm, CraftSession):
            self.text_prefill_llm.reset_caches()
        logger.info("Prefill with %s embedding", "vision" if has_images else "text")
        logits, prefill_time, prefill_tokens_per_sec = self._run_prefill(
            input_embeds,
            has_images=has_images,
        )
        sampler_start = time.perf_counter()
        first_token = to_token_int(sampler(logits, input_ids))
        sampler_time = time.perf_counter() - sampler_start
        logger.info("Decode with %s embedding", "vision" if has_images else "text")
        generated, decode_time, decode_tokens_per_sec, decode_sampler_time = self._run_decode(
            input_ids,
            first_token,
            max_out_len,
            sampler,
            stream_callback,
            has_images=has_images,
        )
        sampler_time += decode_sampler_time

        total_time = time.perf_counter() - total_start_time
        self.last_stats = {
            "prompt_tokens": input_length,
            "generated_tokens": len(generated),
            "image_encode_seconds": image_encode_time,
            "prefill_seconds": prefill_time,
            "decode_seconds": decode_time,
            "prefill_tps": prefill_tokens_per_sec,
            "decode_tps": decode_tokens_per_sec,
            "total_seconds": total_time,
        }
        log_timing_info(
            logger,
            total_time,
            image_encode_time,
            prefill_time,
            prefill_tokens_per_sec,
            decode_time,
            decode_tokens_per_sec,
            sampler_time,
        )
        return thinking_prefix + self.tokenizer.decode(generated, skip_special_tokens=True)

    def chat(
        self,
        conversations: list[dict[str, Any]] | None = None,
        max_out_len: int = 128,
        sampler: Sampler | None = None,
        stream_callback: Callable[[str], None] | None = None,
        *,
        image: Any = None,
        msgs: list[dict[str, Any]] | str | None = None,
        enable_thinking: bool = False,
    ) -> str:
        """Serialize inference because all sessions share one KV cache."""
        with self._inference_lock:
            return self._chat(
                conversations,
                max_out_len=max_out_len,
                sampler=sampler,
                stream_callback=stream_callback,
                image=image,
                msgs=msgs,
                enable_thinking=enable_thinking,
            )


# Keep short aliases for callers that mirror other tiinyexample VLM demos.
MiniCPMV4_5 = MiniCPMV4_5Model
MiniCPMVModel = MiniCPMV4_5Model
