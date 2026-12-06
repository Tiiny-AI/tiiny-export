"""SenseNova reference embedding and full block-causal prefix execution."""

import math

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageOps

from ..common.graph import Graph
from ..common.tensors import pad_tokens


class ReferenceEncoder:
    def __init__(self, root, config, embedding, tokenizer, rotary):
        reference, image = config["reference"], config["image"]
        self.max_images = reference["max_images"]
        self.max_pixels = reference["max_pixels"]
        self.max_tokens = reference["max_tokens"]
        self.patch_size, self.merge_size = image["patch_size"], image["merge_size"]
        self.hidden_size = embedding.shape[-1]
        self.rotary = rotary
        self.context_token = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.start_token = tokenizer.convert_tokens_to_ids("<img>")
        self.session = ort.InferenceSession(
            str(root / reference["embedder_onnx_path"]),
            providers=["CPUExecutionProvider"],
        )
        self.graph = Graph(
            root / reference["prefill_hmm_path"],
            root / config["weight_manifests"]["unified_model"],
        )
        self.capacity = self.graph.input_shapes[0][1]
        self.attention_shape = self.graph.input_shapes[3]

    def encode(self, images):
        visual_embeds, grids = [], []
        if len(images) > self.max_images:
            raise ValueError("Too many reference images")
        reference_encoder = self.session
        for source in images:
            with Image.open(source) as image:
                image = ImageOps.exif_transpose(image).convert("RGBA")
                rgb = Image.new("RGB", image.size, "white")
                rgb.paste(image, mask=image.getchannel("A"))
                ratio = min(1, math.sqrt(self.max_pixels / (rgb.width * rgb.height)))
                rw, rh = (
                    max(32, round(rgb.width * ratio / 32) * 32),
                    max(32, round(rgb.height * ratio / 32) * 32),
                )
                rgb = rgb.resize((rw, rh), Image.Resampling.BICUBIC)
            pixels = torch.from_numpy(np.array(rgb, dtype=np.float32) / 255).permute(2, 0, 1)
            pixels = (pixels - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor(
                [0.229, 0.224, 0.225]
            )[:, None, None]
            ph, pw = (
                rh // self.patch_size,
                rw // self.patch_size,
            )
            out = reference_encoder.run(
                None,
                {
                    "pixel_values": pixels[None].numpy(),
                    "abs_pos_x": np.tile(np.arange(pw, dtype=np.int64), ph),
                    "abs_pos_y": np.repeat(np.arange(ph, dtype=np.int64), pw),
                },
            )[0]
            visual_embeds.append(torch.from_numpy(out).reshape(1, -1, self.hidden_size))
            grids.append((ph // self.merge_size, pw // self.merge_size))
        if sum(v.shape[1] for v in visual_embeds) > self.max_tokens:
            raise ValueError("Reference image tokens exceed the exported capacity")
        return visual_embeds, grids

    def prefill(self, ids, embeds, visual_embeds, grids):
        graph = self.graph
        length = ids.shape[1]
        capacity = self.capacity
        if length > capacity:
            raise ValueError(
                f"Reference/text prefix needs {length} tokens; "
                f"graph supports {capacity}. "
                "Use fewer or smaller references."
            )
        tokens = ids[0]
        context = tokens == self.context_token
        visual = torch.cat(visual_embeds, dim=1)
        if int(context.sum()) != visual.shape[1]:
            raise ValueError("Reference placeholder count disagrees with image encoder")
        embeds[0, context] = visual[0].to(embeds.dtype)
        is_start = tokens == self.start_token
        shifted = torch.cat([torch.zeros(1, dtype=torch.long), is_start.long()])[:-1]
        temporal = (shifted + (~context).long()).cumsum(0) - 1
        spatial_h, spatial_w = (
            torch.zeros(length, dtype=torch.long),
            torch.zeros(length, dtype=torch.long),
        )
        indexes = context.nonzero(as_tuple=True)[0]
        offset = 0
        for gh, gw in grids:
            selected = indexes[offset : offset + gh * gw]
            spatial_h[selected] = torch.arange(gh).repeat_interleave(gw)
            spatial_w[selected] = torch.arange(gw).repeat(gh)
            offset += gh * gw
        ropes = []
        half = self.rotary.cos_spatial.shape[-1] // 2
        for time, spatial, fill in [
            (self.rotary.cos_time, self.rotary.cos_spatial, 1),
            (self.rotary.sin_time, self.rotary.sin_spatial, 0),
        ]:
            rt = time[:, :, temporal]
            rh = spatial[:, :, spatial_h]
            rw = spatial[:, :, spatial_w]
            spatial = torch.cat(
                [
                    rh[..., :half],
                    rw[..., :half],
                    rh[..., half:],
                    rw[..., half:],
                ],
                dim=-1,
            )
            rope = torch.cat([rt, spatial], dim=-1).reshape(1, 1, 2 * length, -1)
            padded = (
                torch.ones(1, 1, 2 * capacity, rope.shape[-1])
                if fill
                else torch.zeros(1, 1, 2 * capacity, rope.shape[-1])
            )
            padded[:, :, : 2 * length] = rope
            ropes.append(padded)
        mask = torch.full(self.attention_shape, -65504.0)
        allowed = (temporal[:, None] == temporal[None, :]) | (
            torch.arange(length)[:, None] >= torch.arange(length)[None, :]
        )
        mask[0, 0, :length, :length] = torch.where(allowed, 0.0, -65504.0)
        mask[..., length:, 0] = 0
        graph(
            pad_tokens(embeds, capacity),
            *ropes,
            mask,
            torch.tensor([0], dtype=torch.int32),
            torch.tensor([length], dtype=torch.int32),
        )
        return length, int(temporal.max()) + 1
