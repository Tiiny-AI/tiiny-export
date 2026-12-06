"""HiDream's visual prompt and RGB reference patch layout."""

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from safetensors.torch import load_file
from transformers import AutoProcessor

from tiiny_example.llm.qwen3_vl.rope import get_mrope_position_ids

from ..common.graph import Graph
from ..common.tensors import pad_tokens
from ..common.vision import vision_inputs


def reference_layout(text_capacity, fix_point, prefix_positions, target_grid, reference_grids, bucket):
    length = prefix_positions.shape[1] - 1
    target_capacity, reference_capacity = (
        bucket.target_tokens,
        bucket.reference_tokens,
    )
    target_count = math.prod(target_grid)
    reference_count = sum(math.prod(grid) for grid in reference_grids)
    total = text_capacity + 1 + target_capacity + reference_capacity
    positions = torch.zeros(3, total)
    positions[:, :length] = prefix_positions[:, :length]
    positions[:, text_capacity] = prefix_positions[:, -1]
    offset = text_capacity + 1
    base = fix_point
    for index, (h, w) in enumerate([target_grid, *reference_grids]):
        count = h * w
        positions[0, offset : offset + count] = base
        positions[1, offset : offset + count] = base + torch.arange(h).repeat_interleave(w)
        positions[2, offset : offset + count] = base + torch.arange(w).repeat(h)
        offset += target_capacity if index == 0 else count
        base += max(h, w)
    target_start = text_capacity + 1
    reference_start = target_start + target_capacity
    mask = torch.full((1, 1, total, total), -65504.0)
    mask[0, 0, :length, :length] = torch.triu(torch.full((length, length), -65504.0), diagonal=1)
    spans = [
        (text_capacity, text_capacity + 1),
        (target_start, target_start + target_count),
        (reference_start, reference_start + reference_count),
    ]
    for a, b in spans:
        mask[..., a:b, :length] = 0
        for c, d in spans:
            mask[..., a:b, c:d] = 0
    for a, b in [
        (length, text_capacity),
        (target_start + target_count, reference_start),
        (reference_start + reference_count, total),
    ]:
        mask[..., a:b, 0] = 0
    return positions, mask


class RotaryEmbedding:
    def __init__(self, head_dim, theta, sections):
        self.inv = theta ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        self.sections = sections

    def __call__(self, positions):
        angles = positions[..., None] * self.inv
        merged = angles[0].clone()
        for axis in (1, 2):
            stop = self.sections[axis] * 3
            merged[:, axis:stop:3] = angles[axis, :, axis:stop:3]
        merged = torch.cat([merged, merged], dim=-1).unsqueeze(0)
        return merged.cos(), merged.sin()


@dataclass
class ReferenceBucket:
    target_tokens: int
    reference_tokens: int
    graph: Graph


class ReferenceEncoder:
    def __init__(self, root, config, embedding, rope):
        weights = config["weight_manifests"]
        vision = config["vision"]
        self.patch_size = config["patch_size"]
        self.text_capacity = config["reference_prefix_capacity"]
        self.fix_point = config["image_position_fix_point"]
        self.vision_capacity = vision["max_patch_tokens"]
        self.vision_patch_size = vision["patch_size"]
        self.vision_grid_side = math.isqrt(vision["num_position_embeddings"])
        self.processor = AutoProcessor.from_pretrained(root / config["tokenizer_dir"], local_files_only=True)
        self.image_token = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.suffix = self.processor.tokenizer(
            "<|boi_token|><|tms_token|>", add_special_tokens=False, return_tensors="pt"
        ).input_ids
        state = load_file(str(root / vision["patch_embed_path"]))
        self.patch_weight, self.patch_bias = (
            state["weight"].flatten(1).float(),
            state["bias"].float(),
        )
        self.vision = Graph(root / vision["hmm_path"], root / weights["vision"])
        self.buckets = [
            ReferenceBucket(
                b["target_tokens"],
                b["reference_tokens"],
                Graph(root / b["hmm_path"], root / weights["reference_denoiser"]),
            )
            for b in sorted(config["reference_denoiser_buckets"], key=lambda b: b["target_tokens"])
        ]
        self.max_reference_tokens = max(b.reference_tokens for b in self.buckets)
        self.embedding, self.rope = embedding, rope

    def prepare(self, prompt, images, width, height, negative_prompt=None):
        patch = self.patch_size
        rgbs, vision_images, patches = [], [], []
        for source in images:
            with Image.open(source) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                edge = min(
                    max(width, height),
                    2048,
                    math.sqrt(self.max_reference_tokens * patch**2 / len(images)),
                )
                ratio = math.sqrt(edge * edge / (image.width * image.height))
                rw = max(patch, int(image.width * ratio) // patch * patch)
                rh = max(patch, int(image.height * ratio) // patch * patch)
                rgb = image.resize((rw, rh), Image.Resampling.LANCZOS)
            rgbs.append(rgb)
            pixels = torch.from_numpy(np.array(rgb, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
            patches.append(
                pixels.reshape(1, 3, rh // patch, patch, rw // patch, patch)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(1, -1, 3 * patch * patch)
            )
            ratio = rw / rh
            vision_area = min(
                384 * 384,
                self.vision_capacity * self.vision_patch_size**2 / len(images),
            )
            vw = max(32, int(math.sqrt(vision_area * ratio)) // 32 * 32)
            vh = max(32, int(math.sqrt(vision_area / ratio)) // 32 * 32)
            vision_images.append(rgb.resize((vw, vh), Image.Resampling.LANCZOS))
        count = sum(p.shape[1] for p in patches)
        target_count = width // patch * (height // patch)
        bucket = next(b for b in self.buckets if b.target_tokens >= target_count and b.reference_tokens >= count)
        processor = self.processor
        visual_outputs = None
        embedding = self.embedding

        def condition(text):
            nonlocal visual_outputs
            content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
            rendered = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = processor(
                text=[rendered],
                images=vision_images,
                do_resize=False,
                return_tensors="pt",
            )
            if visual_outputs is None:
                projected = F.linear(encoded.pixel_values.float(), self.patch_weight, self.patch_bias)
                graph = self.vision.load()
                try:
                    visual_outputs = graph(
                        *vision_inputs(
                            projected,
                            encoded.image_grid_thw,
                            self.vision_capacity,
                            self.vision_grid_side,
                            block_mask=True,
                        )
                    )
                finally:
                    graph.close()
            ids = torch.cat([encoded.input_ids, self.suffix], dim=1)
            length, capacity = ids.shape[1] - 1, self.text_capacity
            if length > capacity:
                raise ValueError("Reference visual prompt exceeds the exported prefix capacity")
            image_token = self.image_token
            visual_mask = ids[0, :-1] == image_token
            slots = int(visual_mask.sum())
            text_embeds = F.embedding(ids[:, :-1], embedding)
            text_embeds[0, visual_mask] = (
                visual_outputs[0].reshape(-1, embedding.shape[-1])[:slots].to(text_embeds.dtype)
            )
            deepstack = []
            for output in visual_outputs[1:]:
                tap = torch.zeros(1, capacity, embedding.shape[-1])
                tap[0, visual_mask.nonzero(as_tuple=True)[0]] = output.reshape(-1, embedding.shape[-1])[:slots]
                deepstack.append(tap)
            prefix_positions = get_mrope_position_ids(ids, encoded.image_grid_thw, image_token)[:, 0]
            positions, mask = reference_layout(
                self.text_capacity,
                self.fix_point,
                prefix_positions,
                (height // patch, width // patch),
                [(im.height // patch, im.width // patch) for im in rgbs],
                bucket,
            )
            cos, sin = self.rope(positions)
            return (
                pad_tokens(text_embeds, capacity),
                cos,
                sin,
                mask,
                deepstack,
            )

        positive = condition(prompt)
        negative = condition(negative_prompt or " ") if negative_prompt is not None else None
        return (
            bucket,
            pad_tokens(torch.cat(patches, dim=1), bucket.reference_tokens),
            positive,
            negative,
        )
