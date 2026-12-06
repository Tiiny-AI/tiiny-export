import numpy as np
import torch
from PIL import Image


def to_image(rgb):
    if not torch.isfinite(rgb).all():
        raise RuntimeError("Image contains NaN or Inf")
    pixels = ((rgb[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(pixels)


def frequency(timestep, dim=256, cosine_first=True, shift=0, period=10000):
    half = dim // 2
    angles = torch.as_tensor(timestep).float().reshape(-1, 1) * torch.exp(
        -np.log(period) * torch.arange(half).float() / (half - shift)
    )
    parts = (angles.cos(), angles.sin()) if cosine_first else (angles.sin(), angles.cos())
    return torch.cat(parts, dim=-1)


def pad_tokens(value, capacity, dim=1):
    if value.shape[dim] > capacity:
        raise ValueError(f"{value.shape[dim]} tokens exceed capacity {capacity}")
    shape = list(value.shape)
    shape[dim] = capacity - value.shape[dim]
    return torch.cat([value, value.new_zeros(shape)], dim=dim)


def key_mask(length, capacity):
    mask = torch.full((1, 1, 1, capacity), -65504.0)
    mask[..., :length] = 0
    return mask


def patchify(value, patch=2):
    batch, channels, height, width = value.shape
    return (
        value.reshape(batch, channels, height // patch, patch, width // patch, patch)
        .permute(0, 2, 4, 3, 5, 1)
        .reshape(batch, -1, patch * patch * channels)
    )


def unpatchify(value, height, width, channels, patch=2):
    return (
        value.reshape(1, height // patch, width // patch, patch, patch, channels)
        .permute(0, 5, 1, 3, 2, 4)
        .reshape(1, channels, height, width)
    )


def tile_starts(length, tile, overlap):
    if not 0 <= overlap < tile:
        raise ValueError("Tile overlap must be smaller than its size")
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, tile - overlap))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def tile_weight(ys, xs, row, col, th, tw, h, w, scale=1):
    weight = torch.ones(1, 1, h * scale, w * scale)
    for axis, (starts, index, tile, length) in enumerate([(ys, row, th, h), (xs, col, tw, w)]):
        current = starts[index]
        before = (starts[index - 1] + tile - current) * scale if index else 0
        after = (current + tile - starts[index + 1]) * scale if index + 1 < len(starts) else 0
        ramp = torch.ones(length * scale)
        if before:
            ramp[:before] *= torch.linspace(1 / (before + 1), 1, before)
        if after:
            ramp[-after:] *= torch.linspace(1, 1 / (after + 1), after)
        weight *= ramp.reshape(1, 1, -1, 1) if axis == 0 else ramp.reshape(1, 1, 1, -1)
    return weight
