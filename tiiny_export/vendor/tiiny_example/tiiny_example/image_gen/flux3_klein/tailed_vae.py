"""CPU tile scheduling and overlap blending for ordinary FLUX 3 VAE HMM graphs.

The callback runs encoder/decoder math on HMM. This module only splits tensors,
replicates short edges and blends outputs; it does not collect GN statistics.
Tile size and overlap are measured in RGB pixels. Latents use packed BCHW layout.
"""

from collections.abc import Callable

import torch


def _tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, tile - overlap))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _axis_weights(starts: list[int], index: int, size: int) -> torch.Tensor:
    weight = torch.ones(size, dtype=torch.float32)
    if index:
        count = starts[index - 1] + size - starts[index]
        if count > 0:
            weight[:count] *= torch.arange(1, count + 1, dtype=torch.float32) / (count + 1)
    if index + 1 < len(starts):
        count = starts[index] + size - starts[index + 1]
        if count > 0:
            weight[-count:] *= torch.arange(count, 0, -1, dtype=torch.float32) / (count + 1)
    return weight


@torch.inference_mode()
def tiled_vae(
    data: torch.Tensor,
    run_tile: Callable[[torch.Tensor], torch.Tensor],
    *,
    mode: str,
    tile_size: int = 512,
    overlap: int = 192,
    progress: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    """Run fixed-size tiles and normalized feather blending; return CPU FP32.

    Decoder: [1,128,H/16,W/16] -> [1,3,H,W].
    Encoder: [1,3,H,W] -> [1,128,H/16,W/16].
    Tile starts stay on the packed-latent grid, preserving 2x2 channel packing.
    The last tile is anchored to the edge; its actual overlap may be larger.
    Axes shorter than one tile use replicate padding, cropped from the result.
    """
    if mode not in ("encoder", "decoder"):
        raise ValueError(f"Unknown tiled VAE mode: {mode}")
    if tile_size <= 0 or tile_size % 16 or overlap < 0 or overlap >= tile_size or overlap % 16:
        raise ValueError("Tile size and overlap must be multiples of 16, with 0 <= overlap < tile size")
    channels = 3 if mode == "encoder" else 128
    if data.ndim != 4 or data.shape[:2] != (1, channels) or min(data.shape[-2:]) <= 0:
        raise ValueError(f"Tiled {mode} input must have shape [1,{channels},H,W] with positive dimensions")
    if not data.is_floating_point() or not torch.isfinite(data).all():
        raise ValueError("Tiled VAE input must be finite and floating point")
    input_scale, output_scale = (16, 1) if mode == "encoder" else (1, 16)
    if any(length % input_scale for length in data.shape[-2:]):
        raise ValueError("Encoder RGB dimensions must be multiples of 16")
    data = data.detach().cpu()
    height, width = (length // input_scale for length in data.shape[-2:])
    tile, border = tile_size // 16, overlap // 16
    ys, xs = _tile_starts(height, tile, border), _tile_starts(width, tile, border)
    output_channels = 128 if mode == "encoder" else 3
    output_height, output_width = height * output_scale, width * output_scale
    output_tile = tile * output_scale
    y_positions, x_positions = [y * output_scale for y in ys], [x * output_scale for x in xs]
    y_weights = [_axis_weights(y_positions, index, output_tile) for index in range(len(ys))]
    x_weights = [_axis_weights(x_positions, index, output_tile) for index in range(len(xs))]
    result = torch.zeros(1, output_channels, output_height, output_width, dtype=torch.float32)
    total_weight = torch.zeros(1, 1, output_height, output_width, dtype=torch.float32)
    completed = 0
    for yi, y in enumerate(ys):
        for xi, x in enumerate(xs):
            row_ids = torch.arange(y * input_scale, (y + tile) * input_scale).clamp_max(data.shape[-2] - 1)
            col_ids = torch.arange(x * input_scale, (x + tile) * input_scale).clamp_max(data.shape[-1] - 1)
            patch = data.index_select(-2, row_ids).index_select(-1, col_ids).contiguous()
            decoded = run_tile(patch)
            expected_shape = (1, output_channels, output_tile, output_tile)
            if not isinstance(decoded, torch.Tensor) or decoded.shape != expected_shape:
                raise ValueError(f"Tiled {mode} graph must return shape {expected_shape}")
            if not torch.isfinite(decoded).all():
                raise FloatingPointError(f"Nonfinite VAE tile at packed origin {(y, x)}")
            decoded = decoded.detach().cpu().float()
            top, left = y_positions[yi], x_positions[xi]
            valid_h, valid_w = min(output_tile, output_height - top), min(output_tile, output_width - left)
            weight = y_weights[yi][:valid_h, None] * x_weights[xi][None, :valid_w]
            result[:, :, top : top + valid_h, left : left + valid_w] += decoded[:, :, :valid_h, :valid_w] * weight
            total_weight[:, :, top : top + valid_h, left : left + valid_w] += weight
            completed += 1
            if progress is not None:
                progress(completed, len(ys) * len(xs))
    if not (total_weight > 0).all():
        raise RuntimeError("Tiled VAE left uncovered pixels")
    return result / total_weight
