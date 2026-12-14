import json
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image, ImageOps
from transformers import AutoTokenizer

from tiiny_example.common.logging import get_logger

from ..common.graph import Graph
from ..common.tensors import frequency, key_mask, pad_tokens
from ..common.text import TextEncoder, load_embedding
from ..common.vae import TiledVAE


logger = get_logger(__name__)


@dataclass
class FluxBucket:
    tokens: int
    graph: Graph
    edit_graph: Graph
    edit_tokens: int = 0
    dynamic_tokens: bool = False


class Flux2KleinModel:
    """FLUX.2 Klein generation and reference-image editing with NPU graphs."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        root = Path(model_dir)
        self.weight_manager = weight_manager
        cfg = json.loads((root / "config.json").read_text())
        weights = cfg["weight_manifests"]
        self.default_steps = cfg["default_steps"]
        self.max_text_tokens = cfg["max_text_tokens"]
        unified = "transformer_input_layout" in cfg
        layout = cfg.get("transformer_input_layout") if unified else cfg.get("transformer_edit_input_layout")
        if layout not in (None, "target_reference_packed"):
            raise ValueError(f"Unsupported FLUX transformer input layout: {layout}")
        if unified and layout is None:
            raise ValueError("FLUX unified transformer requires target_reference_packed layout")
        self.packed_edit = layout == "target_reference_packed"
        self.constraints = cfg["constraints"]
        self.text_encoder = TextEncoder(
            AutoTokenizer.from_pretrained(root / cfg["tokenizer_dir"], local_files_only=True),
            load_embedding(root / cfg["token_embedding_path"]),
            Graph(root / cfg["text_encoder_hmm_path"], root / weights["text_encoder"]),
            self.max_text_tokens,
        )
        self.transformer_buckets = []
        for bucket in sorted(cfg["transformer_buckets"], key=lambda b: b["tokens"]):
            graph = Graph(root / bucket["hmm_path"], root / weights["transformer"])
            if unified:
                edit_graph, edit_tokens = graph, bucket["tokens"]
            else:
                edit_graph = Graph(root / bucket["edit_hmm_path"], root / weights["transformer_edit"])
                edit_tokens = bucket["edit_tokens"] if self.packed_edit else 0
            self.transformer_buckets.append(
                FluxBucket(
                    bucket["tokens"],
                    graph,
                    edit_graph,
                    edit_tokens,
                    dynamic_tokens=bool(bucket.get("dynamic_tokens", False)),
                )
            )
        if self.packed_edit:
            for bucket in self.transformer_buckets:
                min_inputs = 7 if bucket.dynamic_tokens else 5
                if (
                    len(bucket.edit_graph.input_names) < min_inputs
                    or bucket.edit_graph.input_shapes[0][1] != bucket.edit_tokens
                    or bucket.edit_graph.output_shapes[0][1] != bucket.edit_tokens
                ):
                    raise ValueError("FLUX packed config requires matching transformer graphs")
        self.latent_channels = self.transformer_buckets[0].graph.input_shapes[0][-1]
        self.vae = TiledVAE(
            root,
            cfg["vae_decoder_tiling"]["tiles"],
            weights["vae"],
            scale=cfg["vae_scale_factor"] * 2,
            packed=True,
            encoder_tiles=cfg["vae_encoder_tiling"]["tiles"],
            encoder_weights=weights["vae_encoder"],
        )
        from diffusers import FlowMatchEulerDiscreteScheduler

        sched_cfg = json.loads((root / "scheduler/scheduler_config.json").read_text())
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_config(sched_cfg.get("schedule", sched_cfg))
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
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

        started = time.perf_counter()

        if guidance_scale not in (None, 1) or negative_prompt:
            raise ValueError("FLUX.2 Klein uses distilled guidance and a single prompt")
        if width <= 0 or height <= 0 or width % 16 or height % 16:
            raise ValueError("FLUX output dimensions must be positive multiples of 16")
        if width > self.constraints["max_width"] or height > self.constraints["max_height"]:
            raise ValueError("FLUX output dimensions exceed the exported RoPE extent")
        if len(images or []) > 1:
            raise ValueError("FLUX exported RoPE tables support exactly one reference image")
        steps = self.default_steps if steps is None else steps
        references = []
        reference_ids = []
        for index, source in enumerate(images or []):
            with Image.open(source) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                rw = image.width // 16 * 16
                rh = image.height // 16 * 16
                if rw == 0 or rh == 0:
                    raise ValueError("FLUX reference dimensions must be at least 16 pixels")
                if rw > self.constraints["max_width"] or rh > self.constraints["max_height"]:
                    raise ValueError("FLUX reference dimensions exceed the exported RoPE extent")
                latent = self.vae.encode(image.resize((rw, rh), Image.Resampling.LANCZOS))
            references.append(latent.flatten(2).transpose(1, 2))
            ids = torch.zeros(1, rh // 16 * (rw // 16), 4, dtype=torch.int32)
            ids[..., 0] = 10 * (index + 1)
            ids[0, :, 1] = torch.arange(rh // 16).repeat_interleave(rw // 16)
            ids[0, :, 2] = torch.arange(rw // 16).repeat(rh // 16)
            reference_ids.append(ids)
        target_count = width // 16 * (height // 16)
        reference_count = sum(x.shape[1] for x in references)
        if references and self.packed_edit:
            required = target_count + reference_count
            bucket = next(
                (b for b in self.transformer_buckets if required <= b.edit_tokens),
                None,
            )
        else:
            required = max(target_count, reference_count)
            bucket = next(
                (b for b in self.transformer_buckets if required <= b.tokens),
                None,
            )
        if bucket is None:
            raise ValueError(f"No FLUX transformer bucket covers {required} image tokens")
        tokenizer = self.text_encoder.tokenizer
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        conditioning = pad_tokens(self.text_encoder.encode(text), self.max_text_tokens)
        h, w = height // 16, width // 16
        count = h * w
        channels = self.latent_channels
        generator = torch.Generator().manual_seed(seed)
        latents = torch.randn(1, count, channels, generator=generator)
        ids = torch.zeros(1, count, 4, dtype=torch.int32)
        ids[0, :, 1] = torch.arange(h).repeat_interleave(w)
        ids[0, :, 2] = torch.arange(w).repeat(h)
        capacity = bucket.edit_tokens if references and self.packed_edit else bucket.tokens
        if references and self.packed_edit:
            ids = torch.cat([ids, torch.cat(reference_ids, dim=1)], dim=1)
        ids = pad_tokens(ids, capacity)
        # FLUX attends to all fixed text positions, including template padding.
        mask = torch.cat(
            [
                key_mask(self.max_text_tokens, self.max_text_tokens),
                key_mask(count + reference_count if references and self.packed_edit else count, capacity),
            ],
            dim=-1,
        )
        if references:
            reference = torch.cat(references, dim=1)
            if not self.packed_edit:
                reference = pad_tokens(reference, bucket.tokens)
                reference_ids = pad_tokens(torch.cat(reference_ids, dim=1), bucket.tokens)
                mask = torch.cat(
                    [mask, key_mask(reference_count, bucket.tokens)],
                    dim=-1,
                )
        scheduler = self.scheduler
        scheduler.set_timesteps(
            sigmas=torch.linspace(1, 1 / steps, steps).numpy(),
            mu=compute_empirical_mu(count, steps),
        )
        with bucket.edit_graph if references else bucket.graph as dit:
            for i, t in enumerate(scheduler.timesteps):
                if references and self.packed_edit:
                    latent_input = pad_tokens(torch.cat([latents, reference], dim=1), capacity)
                else:
                    latent_input = pad_tokens(latents, capacity)
                if references and not self.packed_edit:
                    prediction = dit(
                        latent_input,
                        conditioning,
                        frequency(t),
                        reference,
                        ids,
                        reference_ids,
                        mask,
                    )[0]
                else:
                    args = [latent_input, conditioning, frequency(t), ids, mask]
                    if bucket.dynamic_tokens:
                        active_img = count + reference_count if references and self.packed_edit else count
                        args.extend(
                            [
                                torch.tensor([self.max_text_tokens + active_img], dtype=torch.int32),
                                torch.tensor([active_img], dtype=torch.int32),
                            ]
                        )
                    prediction = dit(*args)[0]
                latents = scheduler.step(prediction[:, :count], t, latents, return_dict=False)[0]
                logger.info("Denoise %d/%d", i + 1, steps)
        image = self.vae.decode(latents.transpose(1, 2).reshape(1, channels, h, w))
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image
