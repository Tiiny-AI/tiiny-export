"""Packed vision buckets and a chunked Qwen3-VL encoder graph."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoProcessor

from tiiny_example.common.logging import get_logger
from tiiny_example.common.session import (
    CraftSession,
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
from tiiny_example.llm.qwen3_vl.image_processor import ImageBucket
from tiiny_example.llm.qwen3_vl.rope import (
    find_image_token_spans,
    get_mrope_position_ids,
)
from tiiny_example.llm.qwen3_vl.vision_inputs import build_vision_inputs


logger = get_logger(__name__)


def build_packed_vision_inputs(pixels, grid, info):
    _, height, width = [int(n) for n in grid]
    count = height * width
    capacity = int(info["max_patch_tokens"])
    if count > capacity or max(height, width) > info["max_grid_hw"]:
        raise ValueError("Logical image exceeds the declared vision capacity")
    # A packed bucket is exactly the logical grid: no padding to a square canvas.
    bucket = ImageBucket(
        width=width * 16,
        height=height * 16,
        patch_size=16,
        merge_size=2,
        max_patch_tokens=count,
        max_image_tokens=count // 4,
        max_grid_hw=info["max_grid_hw"],
        num_grid_per_side=info["num_grid_per_side"],
    )
    logical = SimpleNamespace(grid_h=height, grid_w=width)
    values = build_vision_inputs(pixels, logical, bucket).inputs
    pad = capacity - count
    for name in ("hidden_states", "rotary_pos_ids", "valid_patch_mask"):
        values[name] = F.pad(values[name], (0, 0, 0, pad))
    for name in ("pos_indices", "pos_weights"):
        values[name] = F.pad(values[name], (0, pad))
    values["attention_mask"] = F.pad(values["attention_mask"], (0, pad), value=torch.finfo(torch.float16).min)
    values["pos_indices"] = values["pos_indices"].int()
    values["rotary_pos_ids"] = values["rotary_pos_ids"].int()
    return values


class Qwen3VLTextEncoderModel:
    """Run the vision buckets, merge image features, then run the chunked text graph."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        t0 = time.perf_counter()
        tcim = load_tcim()

        self.model_dir = Path(model_dir).expanduser().resolve()
        self.config = json.loads((self.model_dir / "config.json").read_text())
        self.processor = AutoProcessor.from_pretrained(self.model_dir / self.config["hf_model_path"])
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.image_token_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.embedding_weight = (
            load_file(str(self.model_dir / self.config["token_embedding_path"]))["weight"]
            .to(torch.float16)
            .contiguous()
        )
        self.weight_manager = weight_manager if weight_manager is not None else tcim.runtime.WeightManager(0)
        install_weight_packages(self.config, self.model_dir, self.weight_manager, tcim=tcim)
        llm_ports = (
            self.model_dir / self.config["prefill_ports_path"] if self.config.get("prefill_ports_path") else None
        )
        self.model = load_session(
            self.model_dir / self.config["hmm_llm_path"],
            self.weight_manager,
            ports_path=llm_ports,
            tcim=tcim,
        )
        self.chunk_length = self.model.get_input_shape(0)[1]
        self.dynamic_vision_config = (
            self.config.get("dynamic_vision") if is_dynamic_vision_config(self.config) else None
        )
        self.dynamic_vision_session = None
        self.vision = {}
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
            # Larger buckets are stripped and reuse the weights of the first one, so load in
            # config order. Several buckets may share one graph; keep it once.
            for info in self.config["models"]:
                path = info["hmm_vision_path"]
                if path not in self.vision:
                    self.vision[path] = load_session(
                        self.model_dir / path,
                        self.weight_manager,
                        tcim=tcim,
                    )
        logger.info("Loaded %s from %s in %.2fs", type(self).__name__, self.model_dir, time.perf_counter() - t0)

    def preprocess(self, messages, images=None, vision_bucket=None):
        """Render the chat prompt and pick the vision bucket that fits the images."""
        info = None
        if images:
            if vision_bucket is None:
                area = max(image.width * image.height for image in images)
                info = next(
                    (b for b in self.config["models"] if b["max_pixels"] >= area),
                    self.config["models"][-1],
                )
            else:
                info = next(
                    b for b in self.config["models"] if f"{b['image_width']}:{b['image_height']}" == vision_bucket
                )
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        kwargs = {"min_pixels": 1024, "max_pixels": info["max_pixels"]} if info else {}
        encoded = self.processor(text=[text], images=images or None, return_tensors="pt", **kwargs)
        if encoded["input_ids"].shape[1] > self.config["context_length"]:
            raise ValueError("Text and images exceed the exported context capacity")
        return encoded, info

    def _vision_features(self, encoded, info):
        features = []
        offset = 0
        if self.dynamic_vision_session is not None and self.dynamic_vision_config is not None:
            head_dim, aligned_dim = resolve_qwen_vision_head_dims(
                self.config,
                model_dir=self.model_dir,
                session=self.dynamic_vision_session,
            )
            merge_size = int(self.config.get("spatial_merge_size", 2))
            num_grid = int(info.get("num_grid_per_side", 48))
            patch_capacity = int(self.dynamic_vision_config["patch_capacity"])
            for grid in encoded["image_grid_thw"]:
                count = int(grid.prod())
                pixels = encoded["pixel_values"][offset : offset + count].half()
                dyn_inputs, active_tokens = build_dynamic_qwen_vision_inputs(
                    pixels,
                    tuple(int(v) for v in grid.tolist()),
                    patch_capacity=patch_capacity,
                    num_grid_per_side=num_grid,
                    head_dim=head_dim,
                    aligned_head_dim=aligned_dim,
                    merge_size=merge_size,
                )
                outputs = run_dynamic_vision(
                    self.dynamic_vision_session,
                    dyn_inputs,
                    family="qwen_vl",
                    active_tokens=active_tokens,
                )
                ordered = [outputs["image_embeds"]]
                for idx in range(3):
                    key = f"deepstack_{idx}"
                    if key in outputs:
                        ordered.append(outputs[key])
                features.append(ordered)
                offset += count
            return features

        session = self.vision[info["hmm_vision_path"]]
        for grid in encoded["image_grid_thw"]:
            count = int(grid.prod())
            pixels = encoded["pixel_values"][offset : offset + count].half()
            values = build_packed_vision_inputs(pixels, grid, info)
            outputs = session.forward([values[name] for name in session.input_names])
            features.append([out.reshape(-1, out.shape[-1])[: count // 4].clone() for out in outputs])
            offset += count
        return features

    @torch.inference_mode()
    def forward(self, encoded, info=None) -> torch.Tensor:
        """Return the hidden state of the final token."""
        ids = encoded["input_ids"]
        embeddings = F.embedding(ids, self.embedding_weight)
        deepstack = [torch.zeros_like(embeddings) for _ in range(3)]
        grids = encoded.get("image_grid_thw")
        if grids is not None:
            spans = find_image_token_spans(ids, self.image_token_id)
            features = self._vision_features(encoded, info)
            if len(spans) != len(features):
                raise ValueError("Image slots and encoder outputs do not match")
            for (start, end), outputs in zip(spans, features):
                if outputs[0].shape[0] != end - start:
                    raise ValueError("Vision output token count does not match the prompt")
                embeddings[0, start:end] = outputs[0]
                for index in range(3):
                    deepstack[index][0, start:end] = outputs[index + 1]

        positions = get_mrope_position_ids(ids, grids, self.image_token_id)
        # Pad once to whole chunks so the loop only has to slice.
        padded_length = -(-ids.shape[1] // self.chunk_length) * self.chunk_length
        positions = F.pad(positions, (0, padded_length - ids.shape[1])).int()
        if isinstance(self.model, CraftSession):
            self.model.reset_caches()
        logits = None
        for past_length in range(0, ids.shape[1], self.chunk_length):
            current_length = min(self.chunk_length, ids.shape[1] - past_length)
            pad = self.chunk_length - current_length
            window = slice(past_length, past_length + current_length)
            logits = self.model.forward(
                [
                    F.pad(embeddings[:, window], (0, 0, 0, pad)),
                    *positions[:, 0, past_length : past_length + self.chunk_length],
                    np.array([past_length], dtype=np.int32),
                    np.array([current_length], dtype=np.int32),
                    *(F.pad(layer[:, window], (0, 0, 0, pad)) for layer in deepstack),
                ]
            )[0]
        return logits.reshape(-1, logits.shape[-1])[-1].float().clone()
