"""Tiled VAE encoding/decoding composed into each latent image generator."""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .graph import Graph
from .tensors import tile_starts, tile_weight, to_image


@dataclass
class Tile:
    width: int
    height: int
    overlap: int
    graph: Graph
    channels: int
    temporal: bool


class TiledVAE:
    def __init__(
        self,
        root,
        decoder_tiles,
        decoder_weights,
        *,
        scale,
        encoder_tiles=(),
        encoder_weights=None,
        packed=False,
    ):
        self.scale = scale
        overlap = "packed_latent_overlap" if packed else "latent_overlap"
        self.decoder_tiles = []
        self.encoder_tiles = []
        for configs, weights, target in [
            (decoder_tiles, decoder_weights, self.decoder_tiles),
            (encoder_tiles, encoder_weights, self.encoder_tiles),
        ]:
            for cfg in configs:
                graph = Graph(root / cfg["hmm_path"], root / weights)
                target.append(
                    Tile(
                        cfg["width"],
                        cfg["height"],
                        cfg[overlap],
                        graph,
                        graph.output_shapes[0][1],
                        len(graph.input_shapes[0]) == 5,
                    )
                )

    def encode(self, image):
        tiles = self.encoder_tiles
        fitting = [t for t in tiles if t.width >= image.width and t.height >= image.height]
        tile = (
            min(fitting, key=lambda t: t.width * t.height) if fitting else max(tiles, key=lambda t: t.width * t.height)
        )
        graph = tile.graph.load()
        scale = self.scale
        width, height = image.size
        if width % scale or height % scale:
            raise ValueError(f"Reference image must be aligned to {scale} pixels")
        pixels = torch.from_numpy(np.array(image, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)[None]
        th, tw = tile.height // scale, tile.width // scale
        overlap = tile.overlap
        lh, lw = height // scale, width // scale
        channels = tile.channels
        canvas, total = torch.zeros(1, channels, lh, lw), torch.zeros(1, 1, lh, lw)
        ys, xs = tile_starts(lh, th, overlap), tile_starts(lw, tw, overlap)
        try:
            for row, y in enumerate(ys):
                for col, x in enumerate(xs):
                    h, w = min(th, lh - y), min(tw, lw - x)
                    piece = pixels[..., y * scale : (y + h) * scale, x * scale : (x + w) * scale]
                    piece = F.pad(
                        piece,
                        (0, (tw - w) * scale, 0, (th - h) * scale),
                        mode="replicate",
                    )
                    if tile.temporal:
                        piece = piece.unsqueeze(2)
                    latent = graph(piece)[0].reshape(1, channels, th, tw)[..., :h, :w]
                    weight = tile_weight(ys, xs, row, col, th, tw, h, w)
                    canvas[..., y : y + h, x : x + w] += latent * weight
                    total[..., y : y + h, x : x + w] += weight
        finally:
            graph.close()
        return canvas / total

    def decode(self, latents):
        tiles = self.decoder_tiles
        tile = max(tiles, key=lambda t: t.width * t.height)
        graph = tile.graph.load()
        scale = self.scale
        th, tw = tile.height // scale, tile.width // scale
        overlap = tile.overlap
        height, width = latents.shape[-2:]
        channels = tile.channels
        canvas = torch.zeros(1, channels, height * scale, width * scale)
        total = torch.zeros(1, 1, height * scale, width * scale)
        ys, xs = tile_starts(height, th, overlap), tile_starts(width, tw, overlap)
        try:
            for row, y in enumerate(ys):
                for col, x in enumerate(xs):
                    h, w = min(th, height - y), min(tw, width - x)
                    piece = latents[..., y : y + h, x : x + w]
                    piece = F.pad(piece, (0, tw - w, 0, th - h))
                    if tile.temporal:
                        piece = piece.unsqueeze(2)
                    rgb = graph(piece)[0].reshape(1, channels, th * scale, tw * scale)[..., : h * scale, : w * scale]
                    weight = tile_weight(ys, xs, row, col, th, tw, h, w, scale)
                    canvas[..., y * scale : (y + h) * scale, x * scale : (x + w) * scale] += rgb * weight
                    total[..., y * scale : (y + h) * scale, x * scale : (x + w) * scale] += weight
        finally:
            graph.close()
        return to_image(canvas / total)
