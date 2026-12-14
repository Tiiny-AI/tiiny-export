import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from tiiny_example.common.logging import get_logger

from ..common.graph import Graph, TokenBucket, select_bucket
from ..common.tensors import (
    frequency,
    key_mask,
    pad_tokens,
    patchify,
    unpatchify,
)
from ..common.text import TextEncoder, load_embedding
from ..common.vae import TiledVAE


logger = get_logger(__name__)


class ZImageModel:
    """Z-Image generation with host patch packing and Euler scheduling."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        root = Path(model_dir)
        self.weight_manager = weight_manager
        cfg = json.loads((root / "config.json").read_text())
        weights = cfg["weight_manifests"]
        self.default_steps = cfg["default_steps"]
        self.default_guidance_scale = cfg["default_guidance_scale"]
        self.text_encoder = TextEncoder(
            AutoTokenizer.from_pretrained(root / cfg["tokenizer_dir"], local_files_only=True),
            load_embedding(root / cfg["token_embedding_path"]),
            Graph(root / cfg["text_encoder_hmm_path"], root / weights["text_encoder"]),
            cfg["max_text_tokens"],
            cached=False,
        )
        self.transformer_buckets = [
            TokenBucket(b["tokens"], Graph(root / b["hmm_path"], root / weights["transformer"]))
            for b in sorted(cfg["transformer_buckets"], key=lambda b: b["tokens"])
        ]
        self.vae = TiledVAE(
            root,
            cfg["vae_decoder_tiling"]["tiles"],
            weights["vae"],
            scale=cfg["vae_scale_factor"],
        )
        self.vae_scaling_factor = cfg.get("vae_scaling_factor", 0.3611)
        self.vae_shift_factor = cfg.get("vae_shift_factor", 0.1159)
        from diffusers import FlowMatchEulerDiscreteScheduler

        sched_cfg = json.loads((root / "scheduler/scheduler_config.json").read_text())
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg.get("schedule", sched_cfg))
        shape = self.transformer_buckets[0].graph.input_shapes
        self.text_capacity = shape[1][0]
        self.latent_channels = shape[0][-1] // 4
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
    ):
        started = time.perf_counter()
        steps = self.default_steps if steps is None else steps
        guidance = self.default_guidance_scale if guidance_scale is None else guidance_scale
        bucket = select_bucket(self.transformer_buckets, width // 16 * (height // 16))
        tokenizer = self.text_encoder.tokenizer
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        positive = self.text_encoder.encode(text)[0]
        negative = None
        if guidance != 1:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": negative_prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            negative = self.text_encoder.encode(text)[0]
        capacity = bucket.tokens
        text_capacity = self.text_capacity
        h, w = height // 16, width // 16
        count = h * w
        channels = self.latent_channels
        latents = torch.randn(1, channels, h * 2, w * 2, generator=torch.Generator().manual_seed(seed))
        image_mask = key_mask(count, capacity)
        scheduler = self.scheduler
        scheduler.set_timesteps(
            sigmas=torch.linspace(1.0, 1.0 / steps, steps).numpy(),
            mu=0.5 + (count - 256) * (1.15 - 0.5) / (4096 - 256),
        )

        def predict(condition, t):
            length = condition.shape[0]
            padded_length = (length + 31) // 32 * 32
            positions = torch.zeros(capacity, 3, dtype=torch.int32)
            positions[:count, 0] = padded_length + 1
            positions[:count, 1] = torch.arange(h).repeat_interleave(w)
            positions[:count, 2] = torch.arange(w).repeat(h)
            text_positions = torch.zeros(text_capacity, 3, dtype=torch.int32)
            text_positions[:padded_length, 0] = torch.arange(1, padded_length + 1)
            named_inputs = {
                "input": pad_tokens(patchify(latents), capacity)[0],
                "cap_feats": pad_tokens(condition, text_capacity, dim=0),
                "x_position_ids": positions,
                "cap_position_ids": text_positions,
                "x_attn_mask": image_mask,
                "cap_attn_mask": key_mask(length, text_capacity),
                "timestep": frequency(1000 - t),
            }
            if "active_tokens" in dit.input_names or len(dit.input_names) >= 9:
                named_inputs["active_tokens"] = torch.tensor([text_capacity + count], dtype=torch.int32)
            if "active_image_tokens" in dit.input_names or len(dit.input_names) >= 9:
                named_inputs["active_image_tokens"] = torch.tensor([count], dtype=torch.int32)
            if len(dit.input_names) == len(named_inputs) and all(name in named_inputs for name in dit.input_names):
                prediction = dit(*(named_inputs[name] for name in dit.input_names))[0]
            else:
                args = [
                    named_inputs["input"],
                    named_inputs["cap_feats"],
                    named_inputs["x_position_ids"],
                    named_inputs["cap_position_ids"],
                    named_inputs["x_attn_mask"],
                    named_inputs["cap_attn_mask"],
                    named_inputs["timestep"],
                ]
                if len(dit.input_names) >= 9:
                    args.extend(
                        [
                            named_inputs["active_tokens"],
                            named_inputs["active_image_tokens"],
                        ]
                    )
                prediction = dit(*args)[0]
            return unpatchify(prediction[:, :count], h * 2, w * 2, channels)

        with bucket.graph as dit:
            for i, t in enumerate(scheduler.timesteps):
                pred = predict(positive, t)
                if negative is not None:
                    uncond = predict(negative, t)
                    pred = uncond + guidance * (pred - uncond)
                latents = scheduler.step(-pred, t, latents, return_dict=False)[0]
                logger.info("Denoise %d/%d", i + 1, steps)
        image = self.vae.decode(latents / self.vae_scaling_factor + self.vae_shift_factor)
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image
