"""Tiled VAE decoding with independent GroupNorm and overlap blending."""

import numpy as np


def select_vae_tile(settings, width, height, requested=None):
    sizes = [int(size.split(":")[0]) for size in settings["tile_sizes"]]
    if requested is not None:
        if type(requested) is not int or requested not in sizes:
            raise ValueError(f"VAE tile size must be one of {sizes} pixels")
        return requested
    fitting = [size for size in sizes if size <= min(width, height)]
    return max(fitting) if fitting else min(sizes)


def _tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _blend_axis(starts, index, tile):
    weights = np.ones(tile, dtype=np.float32)
    if index:
        overlap = starts[index - 1] + tile - starts[index]
        weights[:overlap] *= np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1)
    if index + 1 < len(starts):
        overlap = starts[index] + tile - starts[index + 1]
        if overlap:
            weights[-overlap:] *= np.arange(overlap, 0, -1, dtype=np.float32) / (overlap + 1)
    return weights


def tiled_decode(latents, settings, decode, tile_size=None):
    """decode(tile_latents, pixel_size_key) returns raw RGB [1,3,tile,tile]."""
    if latents.ndim != 4 or latents.shape[0] != 1:
        raise ValueError("Tiled VAE expects a batch of one packed latent image")
    height, width = latents.shape[-2:]
    edge = select_vae_tile(settings, width * 16, height * 16, tile_size)
    key = f"{edge}:{edge}"
    overlap = settings["tile_overlap_pixels"][key]
    if type(overlap) is not int or not 0 <= overlap < edge or overlap % 16:
        raise ValueError("VAE overlap must be a nonnegative multiple of 16 pixels smaller than its tile")
    tile = edge // 16
    stride = (edge - overlap) // 16
    ys, xs = _tile_starts(height, tile, stride), _tile_starts(width, tile, stride)
    pixel_ys, pixel_xs = [value * 16 for value in ys], [value * 16 for value in xs]
    y_weights = [_blend_axis(pixel_ys, i, edge) for i in range(len(ys))]
    x_weights = [_blend_axis(pixel_xs, i, edge) for i in range(len(xs))]
    output = np.zeros((1, 3, height * 16, width * 16), dtype=np.float32)
    total_weight = np.zeros((1, 1, height * 16, width * 16), dtype=np.float32)
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            valid_height, valid_width = min(tile, height - y), min(tile, width - x)
            latent_tile = latents[..., y : y + valid_height, x : x + valid_width]
            if valid_height < tile or valid_width < tile:
                latent_tile = np.pad(
                    latent_tile, ((0, 0), (0, 0), (0, tile - valid_height), (0, tile - valid_width)), mode="edge"
                )
            sample = np.asarray(decode(np.ascontiguousarray(latent_tile), key), dtype=np.float32)
            if sample.shape != (1, 3, edge, edge):
                raise ValueError(f"VAE tile {key} returned {sample.shape}; expected {(1, 3, edge, edge)}")
            h, w = valid_height * 16, valid_width * 16
            py, px = y * 16, x * 16
            weight = y_weights[iy][:h, None] * x_weights[ix][None, :w]
            output[..., py : py + h, px : px + w] += sample[..., :h, :w] * weight
            total_weight[..., py : py + h, px : px + w] += weight
    if np.any(total_weight <= 0):
        raise ValueError("VAE tile windows did not cover the complete image")
    return output / total_weight
