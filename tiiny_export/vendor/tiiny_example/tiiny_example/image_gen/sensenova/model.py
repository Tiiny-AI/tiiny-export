import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from tiiny_example.common.logging import get_logger

from ..common.graph import Graph, TokenBucket, select_bucket
from ..common.tensors import (
    frequency,
    pad_tokens,
    patchify,
    to_image,
    unpatchify,
)
from ..common.text import load_embedding
from .prompt import SYSTEM_PROMPT
from .reference import ReferenceEncoder
from .rotary import RotaryEmbedding


logger = get_logger(__name__)


class SenseNovaModel:
    """
    SenseNova U1/U1.5 with CPU image embedding, NPU MoT and optional CPU pixel head.
    """

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        root = Path(model_dir)
        self.weight_manager = weight_manager
        cfg = json.loads((root / "config.json").read_text())
        weights = root / cfg["weight_manifests"]["unified_model"]
        self.default_steps = cfg["default_steps"]
        self.default_guidance_scale = cfg["default_guidance_scale"]
        self.image_patch_size = cfg["image"]["patch_size"]
        self.patch_size = self.image_patch_size * cfg["image"]["merge_size"]
        self.text_chunk = cfg["text"]["prefill_length"]
        self.text_max_length = cfg["text"]["max_length"]
        self.noise_max = cfg["noise_scale_max_value"]
        self.noise_scale = cfg["noise_scale"]
        self.noise_base_tokens = cfg["noise_scale_base_image_seq_len"]
        self.timestep_epsilon = cfg["timestep_epsilon"]
        self.shift = json.loads((root / "scheduler/scheduler_config.json").read_text())["shift"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            root / cfg["tokenizer_dir"], local_files_only=True, trust_remote_code=True
        )
        self.embedding = load_embedding(root / cfg["token_embedding_path"]).half()
        self.rotary = RotaryEmbedding(root / cfg["rotary_embedding_path"])
        self.text_prefill = Graph(root / cfg["text"]["prefill_hmm_path"], weights)
        buckets = cfg["image_llm_core_buckets"] if "pixel_head_onnx_path" in cfg else cfg["denoiser_buckets"]
        self.target_buckets = [
            TokenBucket(b["tokens"], Graph(root / b["hmm_path"], weights))
            for b in sorted(buckets, key=lambda b: b["tokens"])
        ]
        self.reference_encoder = ReferenceEncoder(root, cfg, self.embedding, self.tokenizer, self.rotary)
        self.image_encoder = ort.InferenceSession(
            str(root / cfg["image"]["embedder_onnx_path"]),
            providers=["CPUExecutionProvider"],
        )
        self.pixel_head = None
        if "pixel_head_onnx_path" in cfg:
            self.pixel_head = ort.InferenceSession(
                str(root / cfg["pixel_head_onnx_path"]),
                providers=["CPUExecutionProvider"],
            )
            info = self.pixel_head.get_inputs()[0]
            self.pixel_head_input = info.name
            self.pixel_head_dtype = np.float16 if info.type == "tensor(float16)" else np.float32
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, root, time.perf_counter() - started)

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        width=512,
        height=512,
        steps=None,
        guidance_scale=None,
        negative_prompt="",
        seed=42,
        images=None,
    ):
        started = time.perf_counter()
        steps = self.default_steps if steps is None else steps
        guidance = self.default_guidance_scale if guidance_scale is None else guidance_scale
        patch = self.patch_size
        h, w = height // patch, width // patch
        count = h * w
        bucket = select_bucket(self.target_buckets, count)
        tokenizer, embedding = self.tokenizer, self.embedding
        prefill = self.text_prefill.load()
        target = bucket.graph.load(prefill.manager, cache_source=prefill)
        reference_prefill = None
        visual_embeds, grids = [], []
        if images:
            visual_embeds, grids = self.reference_encoder.encode(images)
            reference_prefill = self.reference_encoder.graph.load(prefill.manager, cache_source=prefill)
        image_encoder, pixel_head = self.image_encoder, self.pixel_head
        chunk = self.text_chunk
        abs_x = np.tile(
            np.arange(width // self.image_patch_size, dtype=np.int64),
            height // self.image_patch_size,
        )
        abs_y = np.repeat(
            np.arange(height // self.image_patch_size, dtype=np.int64),
            width // self.image_patch_size,
        )
        maximum = self.noise_max
        noise_scale = min(
            self.noise_scale * math.sqrt(count / self.noise_base_tokens),
            maximum,
        )
        z = patchify(
            torch.randn(1, 3, height, width, generator=torch.Generator().manual_seed(seed)) * noise_scale,
            patch,
        )
        sigmas = torch.linspace(1, 0, steps + 1)
        shift = self.shift
        times = 1 - shift * sigmas / (1 + (shift - 1) * sigmas)
        noise_frequency = frequency(noise_scale / maximum).unsqueeze(1)

        def prefix(text, system, suffix):
            if images:
                text = "".join(f"Image-{i + 1}:<image>\n" for i in range(len(images))) + text
            rendered = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
            rendered += f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n{suffix}"
            if images:
                for gh, gw in grids:
                    rendered = rendered.replace("<image>", "<img>" + "<IMG_CONTEXT>" * (gh * gw) + "</img>", 1)
            ids = tokenizer(rendered, return_tensors="pt").input_ids
            length = ids.shape[1]
            if length > self.text_max_length:
                raise ValueError("Prompt exceeds the exported text cache")
            embeds = F.embedding(ids, embedding)
            if images:
                return self.reference_encoder.prefill(ids, embeds, visual_embeds, grids)
            for start in range(0, length, chunk):
                valid = min(chunk, length - start)
                prefill(
                    pad_tokens(embeds[:, start : start + valid], chunk),
                    self.rotary.cos_time[:, :, start : start + chunk],
                    self.rotary.sin_time[:, :, start : start + chunk],
                    torch.tensor([start], dtype=torch.int32),
                    torch.tensor([valid], dtype=torch.int32),
                )
            return length, length

        positive_length = prefix(prompt, SYSTEM_PROMPT, "<think>\n\n</think>\n\n<img>") if guidance == 1 else None

        def predict(t, image, text, system, suffix):
            # Refill the shared text cache for each CFG branch; target
            # graphs never change its prefix.
            length, rope_position = positive_length if positive_length is not None else prefix(text, system, suffix)
            cos, sin = self.rotary.image(rope_position, h, w, bucket.tokens)
            mask = torch.full(target.input_shapes[5], -65504.0)
            mask[..., : length + count] = 0
            out_inputs = [
                pad_tokens(image, bucket.tokens),
                frequency(t).unsqueeze(1),
                noise_frequency,
                cos,
                sin,
                mask,
                torch.tensor([length], dtype=torch.int32),
                torch.tensor([count], dtype=torch.int32),
            ]
            if "active_tokens" in target.input_names:
                out_inputs.append(torch.tensor([count], dtype=torch.int32))
            out = target(*out_inputs)[0]
            if pixel_head:
                hidden = out[:, :count].reshape(1, h, w, -1).numpy()
                hidden = hidden.astype(self.pixel_head_dtype)
                out = torch.from_numpy(pixel_head.run(None, {self.pixel_head_input: hidden})[0])
            return (out[:, :count] - z) / max(1 - float(t), self.timestep_epsilon)

        try:
            for i in range(steps):
                image = unpatchify(z, height, width, 3, patch)
                feeds = {
                    "pixel_values": image.numpy(),
                    "abs_pos_x": abs_x,
                    "abs_pos_y": abs_y,
                }
                image = torch.from_numpy(image_encoder.run(None, feeds)[0]).reshape(1, count, -1)
                pred = predict(
                    times[i],
                    image,
                    prompt,
                    SYSTEM_PROMPT,
                    "<think>\n\n</think>\n\n<img>",
                )
                if guidance != 1:
                    uncond = predict(times[i], image, negative_prompt, "", "<img>")
                    pred = uncond + guidance * (pred - uncond)
                z += (times[i + 1] - times[i]) * pred
                logger.info("Denoise %d/%d", i + 1, steps)
        finally:
            target.close()
            if reference_prefill:
                reference_prefill.close()
            prefill.close()
        image = to_image(unpatchify(z, height, width, 3, patch))
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image
