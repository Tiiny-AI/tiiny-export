import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from tiiny_example.common.logging import get_logger

from ..common.graph import Graph, TokenBucket, select_bucket
from ..common.tensors import frequency, key_mask, pad_tokens
from ..common.text import TextEncoder, load_embedding
from ..common.vae import TiledVAE


logger = get_logger(__name__)


class Krea2Model:
    """Krea 2 Turbo generation using twelve text feature layers."""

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
            TokenBucket(
                b["tokens"],
                Graph(root / b["hmm_path"], root / weights["transformer"]),
                dynamic_tokens=bool(b.get("dynamic_tokens", False)),
            )
            for b in sorted(cfg["transformer_buckets"], key=lambda b: b["tokens"])
        ]
        self.vae = TiledVAE(
            root,
            cfg["vae_decoder_tiling"]["tiles"],
            weights["vae"],
            scale=cfg["vae_scale_factor"],
        )
        from diffusers import FlowMatchEulerDiscreteScheduler

        sched_cfg = json.loads((root / "scheduler/scheduler_config.json").read_text())
        sched_cfg = sched_cfg.get("schedule", sched_cfg)
        self.shift_mu = float(sched_cfg.get("shift_mu", 1.15))
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg)
        self.text_capacity = self.transformer_buckets[0].graph.input_shapes[1][1]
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
        prefix = (
            "<|im_start|>system\nDescribe the image by detailing the color, "
            "shape, size, texture, "
            "quantity, text, spatial relationships of the objects and "
            "background:<|im_end|>\n"
            "<|im_start|>user\n"
        )
        suffix = "<|im_end|>\n<|im_start|>assistant\n"
        # Keep the original template's fixed prefix out of the DiT condition.
        positive = self.text_encoder.encode(prefix + prompt + suffix)[:, 34:]
        negative = self.text_encoder.encode(prefix + negative_prompt + suffix)[:, 34:] if guidance != 1 else None
        text_capacity = self.text_capacity
        h, w = height // 16, width // 16
        count = h * w
        positions = torch.zeros(text_capacity + bucket.tokens, 3, dtype=torch.int32)
        positions[text_capacity : text_capacity + count, 1] = torch.arange(h).repeat_interleave(w)
        positions[text_capacity : text_capacity + count, 2] = torch.arange(w).repeat(h)
        latents = torch.randn(1, count, 64, generator=torch.Generator().manual_seed(seed))
        scheduler = self.scheduler
        scheduler.set_timesteps(sigmas=torch.linspace(1, 1 / steps, steps).numpy(), mu=self.shift_mu)

        def predict(condition, t):
            args = [
                pad_tokens(latents, bucket.tokens),
                pad_tokens(condition, text_capacity),
                frequency(t).unsqueeze(1),
                positions,
                key_mask(condition.shape[1], text_capacity),
                key_mask(count, bucket.tokens),
            ]
            if bucket.dynamic_tokens:
                args.extend(
                    [
                        torch.tensor([text_capacity + count], dtype=torch.int32),
                        torch.tensor([count], dtype=torch.int32),
                    ]
                )
            return dit(*args)[0][:, :count]

        with bucket.graph as dit:
            for i, t in enumerate(scheduler.timesteps):
                pred = predict(positive, t)
                if negative is not None:
                    uncond = predict(negative, t)
                    pred = uncond + guidance * (pred - uncond)
                latents = scheduler.step(pred, t, latents, return_dict=False)[0]
                logger.info("Denoise %d/%d", i + 1, steps)
        latents = latents.reshape(1, h, w, 16, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, 16, h * 2, w * 2)
        image = self.vae.decode(latents)
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image
