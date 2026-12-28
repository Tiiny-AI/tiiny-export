"""Qwen3.5 dense/MoE text and image inference with hybrid-attention graphs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import PreTrainedTokenizerBase

from tiiny_example.architectures.qwen3_vl.dynamic import build_dynamic_qwen_vision_inputs, resolve_qwen_vision_head_dims
from tiiny_example.architectures.qwen3_vl.image_processor import Qwen3VLImageProcessor
from tiiny_example.architectures.qwen3_vl.rope import (
    find_image_token_spans,
    get_mrope_position_ids,
)
from tiiny_example.common.dynamic_vision import run_dynamic_vision
from tiiny_example.common.logging import get_logger
from tiiny_example.common.runtime.craft import CraftSession
from tiiny_example.common.runtime.ports import PortMap
from tiiny_example.common.runtime.resources import SessionOwner
from tiiny_example.common.runtime.session import HmSession
from tiiny_example.common.runtime.weights import install_weight_packages
from tiiny_example.common.tokenizers.tokenizer_utils import (
    build_tokenizer_from_dir,
)
from tiiny_example.llm.common.cache import load_attention_pair
from tiiny_example.llm.common.generation import GenerationConfig, generate_tokens
from tiiny_example.llm.qwen3_5.mtp import generate_mtp_tokens
from tiiny_example.llm.qwen3_5.state import VERIFY_ROLLBACK_PORTS, HybridStatePool


logger = get_logger(__name__)


class Qwen3_5Model(SessionOwner):
    """Run Qwen3.5 text graphs, plus the optional vision encoder."""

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

        self.verify: CraftSession | None = None
        self.gdn_commit: CraftSession | None = None
        self.mtp_prefill: CraftSession | None = None
        self.mtp_catchup: CraftSession | None = None
        self.mtp_decode: CraftSession | None = None
        self.state_pool: HybridStatePool | None = None
        self.num_draft_tokens = 0
        self.verify_length = 0
        self.mtp_prefill_length = 0
        if "mtp" in config:
            mtp_cfg = config["mtp"]
            self.verify_length = int(mtp_cfg["verify_length"])
            self.num_draft_tokens = int(mtp_cfg["num_draft_tokens"])
            if self.verify_length != self.num_draft_tokens + 1:
                raise ValueError(
                    f"mtp.verify_length ({self.verify_length}) must equal "
                    f"mtp.num_draft_tokens + 1 ({self.num_draft_tokens + 1})"
                )
            self.verify = self.open_session(
                self.model_dir / config["verify_path"],
                ports_path=self.model_dir / config["verify_ports_path"],
                dummy_all_caches=True,
            )
            if self.verify.input_shape("hidden")[1] != self.verify_length:
                raise ValueError(
                    f"Verify graph width {self.verify.input_shape('hidden')[1]} "
                    f"does not match mtp.verify_length {self.verify_length}"
                )
            commit_ports_path = self.model_dir / mtp_cfg["commit_ports_path"]
            commit_pm = PortMap.from_file(commit_ports_path)
            missing_rollback = [name for name in VERIFY_ROLLBACK_PORTS if name not in commit_pm.input_map]
            if missing_rollback:
                raise ValueError(f"gdn_commit ports metadata is missing rollback inputs: {missing_rollback}")
            commit_dummies = [phys for _, phys, _ in commit_pm.cache_ports] + [
                commit_pm.resolve_input(name) for name in VERIFY_ROLLBACK_PORTS
            ]
            self.gdn_commit = self.open_session(
                self.model_dir / mtp_cfg["commit_path"],
                ports_path=commit_ports_path,
                dummy_inputs=commit_dummies,
            )
            self.prefill.require_outputs(("logits", "hidden_states"))
            self.verify.require_outputs(("logits", "hidden_states", *VERIFY_ROLLBACK_PORTS))
            self.decode.require_outputs(("logits", "hidden_states"))
            self.state_pool = HybridStatePool(
                self.prefill,
                self.verify,
                self.gdn_commit,
                self.decode,
                self.verify_length,
            )
            self._sessions.callback(self.state_pool.close)

            self.mtp_prefill = self.open_session(
                self.model_dir / mtp_cfg["prefill_path"],
                ports_path=self.model_dir / mtp_cfg["prefill_ports_path"],
            )
            self.mtp_catchup = self.open_session(
                self.model_dir / mtp_cfg["catchup_path"],
                ports_path=self.model_dir / mtp_cfg["catchup_ports_path"],
                dummy_all_caches=True,
            )
            self.mtp_decode = self.open_session(
                self.model_dir / mtp_cfg["decode_path"],
                ports_path=self.model_dir / mtp_cfg["decode_ports_path"],
                dummy_all_caches=True,
            )
            self.mtp_prefill.require_outputs(("mtp_hidden_states",))
            self.mtp_catchup.require_outputs(("mtp_hidden_states",))
            self.mtp_decode.require_outputs(("logits", "mtp_hidden_states"))
            self.mtp_prefill.bind_shared_caches(self.mtp_catchup)
            self.mtp_prefill.bind_shared_caches(self.mtp_decode)
            self.mtp_prefill_length = int(self.mtp_prefill.input_shape("target_hidden")[1])
            if self.mtp_catchup.input_shape("target_hidden")[1] != self.num_draft_tokens:
                raise ValueError(
                    f"MTP catchup graph width {self.mtp_catchup.input_shape('target_hidden')[1]} "
                    f"does not match mtp.num_draft_tokens {self.num_draft_tokens}"
                )
            if self.mtp_decode.input_shape("target_hidden")[1] != 1:
                raise ValueError("The MTP decode graph must accept one token")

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
        if "dynamic_vision" in config:
            self.processor = Qwen3VLImageProcessor(self.model_dir, config)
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

    def reset_state(self) -> None:
        state_pool = getattr(self, "state_pool", None)
        if state_pool is not None:
            state_pool.reset()
        else:
            self.prefill.reset_caches()
            self.prefill.bind_shared_caches(self.decode)
        mtp_prefill = getattr(self, "mtp_prefill", None)
        if mtp_prefill is not None:
            mtp_prefill.reset_caches()
            mtp_catchup = getattr(self, "mtp_catchup", None)
            if mtp_catchup is not None:
                mtp_prefill.bind_shared_caches(mtp_catchup)
            mtp_decode = getattr(self, "mtp_decode", None)
            if mtp_decode is not None:
                mtp_prefill.bind_shared_caches(mtp_decode)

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
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        seed: int | None = None,
        use_mtp: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """Generate from a prompt, or from embeddings plus M-RoPE positions for images."""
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

        # For text all three M-RoPE axes advance together; images supply their own ids.
        if position_ids is None:
            position_ids = torch.arange(input_length, dtype=torch.int32).expand(3, 1, -1)
        position_ids = position_ids.to(torch.int32)
        next_position = int(position_ids.max()) + 1

        self.reset_state()
        if use_mtp and getattr(self, "mtp_decode", None) is not None:
            return generate_mtp_tokens(
                prefill=self.prefill,
                verify=self.verify,
                decode=self.decode,
                mtp_prefill=self.mtp_prefill,
                mtp_catchup=self.mtp_catchup,
                mtp_decode=self.mtp_decode,
                state_pool=self.state_pool,
                embedding_weight=self.embedding_weight,
                embeddings=embeddings,
                position_ids=position_ids,
                next_position=next_position,
                prompt_ids=prompt_ids,
                input_length=input_length,
                context_length=self.context_length,
                prefill_length=self.prefill_length,
                mtp_prefill_length=self.mtp_prefill_length,
                num_draft_tokens=self.num_draft_tokens,
                verify_length=self.verify_length,
                limit=limit,
                generation=generation,
                sampler=sampler,
                eos_ids=self.eos_ids,
                tokenizer=self.tokenizer,
                total_start=total_start,
            )

        # The recurrent branch multiplies by 1 for real tokens and 0 for padding.
        token_offsets = torch.arange(self.prefill_length)[None, :]
        start = time.perf_counter()
        logits = None
        for past_length in range(0, input_length, self.prefill_length):
            chunk = embeddings[:, past_length : past_length + self.prefill_length]
            current_length = int(chunk.shape[1])
            pad = self.prefill_length - current_length
            positions = F.pad(position_ids[:, :, past_length : past_length + current_length], (0, pad))
            inputs = {
                "hidden": F.pad(chunk, (0, 0, 0, pad)),
                "time_position_ids": positions[0, 0],
                "height_position_ids": positions[1, 0],
                "width_position_ids": positions[2, 0],
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([current_length], dtype=torch.int32),
                "linear_mask": (token_offsets < current_length).half(),
            }
            logits = self.prefill.run_named(inputs, outputs=("logits",))["logits"]
        prefill_seconds = time.perf_counter() - start

        state_pool = getattr(self, "state_pool", None)

        def decode_step(token_id: int, past_length: int) -> torch.Tensor:
            token_embeddings = F.embedding(torch.tensor([[token_id]]), self.embedding_weight)
            positions = torch.full(
                (3, 1, 1),
                next_position + past_length - input_length,
                dtype=torch.int32,
            )
            inputs = {
                "hidden": token_embeddings,
                "time_position_ids": positions[0, 0],
                "height_position_ids": positions[1, 0],
                "width_position_ids": positions[2, 0],
                "valid": torch.tensor([past_length], dtype=torch.int32),
                "current": torch.tensor([1], dtype=torch.int32),
                "linear_mask": torch.ones((1, 1), dtype=torch.float16),
            }
            step_logits = self.decode.run_named(inputs, outputs=("logits",))["logits"]
            if state_pool is not None:
                state_pool.sync_from_decode()
            return step_logits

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
        use_mtp: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        if self.dynamic_vision_session is None:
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
            min_p=min_p,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            seed=seed,
            use_mtp=use_mtp,
        )
        stats["vision_seconds"] = vision_seconds
        stats["total_seconds"] = time.perf_counter() - total_start
        return response, stats
