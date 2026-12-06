from __future__ import annotations

import torch
from torch import nn


# Power-of-two range factors calibrated on Base 512x512 positive/negative trajectories.
# The transformation is source-equivalent; range coverage still requires per-profile validation.
_BASE_FP16_SCALES = {
    "noise_refiner.0": (0.25, 0.25, 0.25, 0.001953125, 1.0, 0.015625, 0.0001220703125, 1.0),
    "noise_refiner.1": (1.0, 1.0, 1.0, 0.125, 1.0, 0.0078125, 0.00048828125, 1.0),
    "context_refiner.0": (1.0, 1.0, 1.0, 0.03125, 1.0, 1.0, 0.5, 1.0),
    "context_refiner.1": (1.0, 1.0, 1.0, 0.5, 1.0, 1.0, 1.0, 1.0),
    "layers.0": (1.0, 1.0, 1.0, 0.0078125, 1.0, 0.001953125, 0.000244140625, 1.0),
    "layers.1": (1.0, 1.0, 1.0, 0.0625, 1.0, 0.00390625, 0.000244140625, 1.0),
    "layers.2": (1.0, 1.0, 1.0, 0.00390625, 1.0, 0.03125, 0.001953125, 1.0),
    "layers.3": (1.0, 0.5, 1.0, 0.0078125, 1.0, 0.0078125, 0.00048828125, 1.0),
    "layers.4": (1.0, 1.0, 1.0, 0.03125, 1.0, 0.0078125, 0.0009765625, 1.0),
    "layers.5": (1.0, 0.5, 1.0, 0.015625, 1.0, 0.03125, 0.001953125, 1.0),
    "layers.6": (1.0, 1.0, 1.0, 0.015625, 1.0, 0.00390625, 0.000244140625, 1.0),
    "layers.7": (1.0, 0.5, 1.0, 0.03125, 1.0, 0.03125, 0.0009765625, 1.0),
    "layers.8": (1.0, 0.5, 1.0, 0.03125, 1.0, 0.0078125, 0.00048828125, 1.0),
    "layers.9": (1.0, 0.5, 1.0, 0.0625, 1.0, 0.015625, 0.001953125, 1.0),
    "layers.10": (1.0, 0.5, 1.0, 0.0625, 1.0, 0.0078125, 0.0009765625, 1.0),
    "layers.11": (1.0, 0.5, 1.0, 0.0625, 1.0, 0.015625, 0.0009765625, 1.0),
    "layers.12": (1.0, 0.25, 0.5, 0.125, 1.0, 0.00390625, 0.000244140625, 1.0),
    "layers.13": (1.0, 0.25, 0.25, 0.03125, 1.0, 0.001953125, 0.00048828125, 1.0),
    "layers.14": (0.5, 0.125, 0.5, 0.0625, 1.0, 0.0009765625, 0.000244140625, 1.0),
    "layers.15": (1.0, 0.125, 0.5, 0.0625, 1.0, 0.0078125, 0.00048828125, 1.0),
    "layers.16": (0.25, 0.125, 0.25, 0.015625, 1.0, 0.00390625, 0.00048828125, 1.0),
    "layers.17": (1.0, 0.125, 0.5, 0.03125, 1.0, 0.001953125, 0.00048828125, 1.0),
    "layers.18": (0.5, 0.125, 0.25, 0.03125, 1.0, 0.015625, 0.0009765625, 1.0),
    "layers.19": (1.0, 0.25, 1.0, 0.0625, 1.0, 0.0078125, 0.0009765625, 1.0),
    "layers.20": (1.0, 0.25, 1.0, 0.125, 1.0, 0.0078125, 0.0009765625, 1.0),
    "layers.21": (1.0, 0.125, 0.5, 0.125, 1.0, 0.03125, 0.00390625, 1.0),
    "layers.22": (0.5, 0.125, 0.25, 0.125, 1.0, 0.015625, 0.001953125, 1.0),
    "layers.23": (0.5, 0.0625, 0.25, 0.03125, 1.0, 0.03125, 0.0078125, 1.0),
    "layers.24": (0.5, 0.125, 0.25, 0.0625, 1.0, 0.03125, 0.0078125, 1.0),
    "layers.25": (0.125, 0.03125, 0.0625, 0.0078125, 0.25, 0.015625, 0.00390625, 1.0),
    "layers.26": (0.25, 0.0625, 0.125, 0.015625, 0.5, 0.015625, 0.001953125, 1.0),
    "layers.27": (0.0625, 0.015625, 0.0625, 0.0078125, 0.125, 0.001953125, 0.00048828125, 1.0),
    "layers.28": (0.015625, 0.00390625, 0.015625, 0.00390625, 0.015625, 0.0009765625, 0.0001220703125, 1.0),
    "layers.29": (0.5, 0.5, 1.0, 1.0, 1.0, 0.00390625, 0.00048828125, 1.0),
}


@torch.no_grad()
def scale_base_transformer_weights(model: nn.Module) -> dict[str, tuple[float, ...]]:
    blocks = {
        name: module
        for name, module in model.named_modules()
        if hasattr(module, "attention_norm2") and hasattr(module, "ffn_norm2")
    }
    if blocks.keys() != _BASE_FP16_SCALES.keys():
        raise ValueError("Z-Image Base FP16 scaling requires the validated 2 noise, 2 context and 30 joint blocks")
    for name, (sq, sk, sv, so, sa, sg, sf, sx) in _BASE_FP16_SCALES.items():
        block = blocks[name]
        attention, ffn = block.attention, block.feed_forward
        # Fold input scaling into norm gamma and compensate in existing Linear weights.
        for norm, factor in ((block.attention_norm1, sa), (block.ffn_norm1, sx)):
            norm.weight.mul_(factor)
            if norm.bias is not None:
                norm.bias.mul_(factor)
        for linear, weight_factor, bias_factor in (
            (attention.to_q, sq / sa, sq),
            (attention.to_k, sk / sa, sk),
            (attention.to_v, sv / sa, sv),
            (attention.to_out[0], so / sv, so),
            (ffn.w1, 1.0 / sx, 1.0),
            (ffn.w3, sg / sx, sg),
            (ffn.w2, sf / sg, sf),
        ):
            linear.weight.mul_(weight_factor)
            if linear.bias is not None:
                linear.bias.mul_(bias_factor)
        # RMSNorm(s*x, s*s*eps) = RMSNorm(x, eps) for positive s.
        for norm, factor in (
            (attention.norm_q, sq),
            (attention.norm_k, sk),
            (block.attention_norm2, so),
            (block.ffn_norm2, sf),
        ):
            norm.eps *= factor * factor
    return dict(_BASE_FP16_SCALES)
