# Copyright 2026 The MiniMax and HuggingFace Teams. All rights reserved.
# Licensed under the Apache License, Version 2.0.
# Formulas copied/adapted from diffusers f598e6e6a99528858b962c1399c45b59a6c25484.
"""CPU layouts, FP32 RoPE, fixed PDD timesteps and ImageNet RGB conversion."""

import math

import numpy as np


FP16_MIN = np.finfo(np.float16).min


def vae_window_axis(length, tile_size=256, min_overlap=64, compression_ratio=16):
    """Original pixel-space window starts and round-robin overlap allocation."""
    if length < tile_size or length % compression_ratio:
        raise ValueError("Output sides must fit the shared VAE tile and align to the latent grid")
    count = max(1, math.ceil((length - min_overlap) / (tile_size - min_overlap)))
    if count == 1:
        return (0,), ()
    overlaps = [min_overlap] * (count - 1)
    slack = count * tile_size - sum(overlaps) - length
    for i in range(slack // compression_ratio):
        overlaps[i % (count - 1)] += compression_ratio
    starts = [0]
    for overlap in overlaps:
        starts.append(starts[-1] + tile_size - overlap)
    return tuple(starts), tuple(overlaps)


def stitch_vae_tiles(tiles, height_overlaps, width_overlaps):
    """Match native vertical-before-horizontal blending with unblended neighbours."""

    def blend(previous, current, extent, axis):
        shape = [1] * 4
        shape[axis] = extent
        weight = (np.arange(extent, dtype=np.float32) / extent).reshape(shape)
        before, begin, rest = [slice(None)] * 4, [slice(None)] * 4, [slice(None)] * 4
        before[axis], begin[axis], rest[axis] = (
            slice(-extent, None),
            slice(0, extent),
            slice(extent, None),
        )
        mixed = previous[tuple(before)] * (1 - weight) + current[tuple(begin)] * weight
        return np.concatenate((mixed, current[tuple(rest)]), axis=axis)

    result_rows = []
    for i, row in enumerate(tiles):
        pieces = []
        for j, original in enumerate(row):
            value = original
            if i:
                value = blend(tiles[i - 1][j], value, height_overlaps[i - 1], 2)
            if j:
                value = blend(row[j - 1], value, width_overlaps[j - 1], 3)
            if i < len(tiles) - 1:
                value = value[:, :, : -height_overlaps[i], :]
            if j < len(row) - 1:
                value = value[:, :, :, : -width_overlaps[j]]
            pieces.append(value)
        result_rows.append(np.concatenate(pieces, axis=3))
    return np.concatenate(result_rows, axis=2)


def key_mask(capacity, valid):
    if not 0 < valid <= capacity:
        raise ValueError("Valid text length must fit the text capacity")
    mask = np.full((1, 1, 1, capacity), FP16_MIN, dtype=np.float16)
    mask[..., :valid] = 0
    return mask


def text_encoder_inputs(input_ids, embedding, text_config, capacity=256):
    ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
    if not 0 < len(ids) <= capacity:
        raise ValueError(f"Prompt needs {len(ids)} tokens; text capacity is {capacity}")
    if np.any(ids < 0) or np.any(ids >= embedding.shape[0]):
        raise ValueError("Tokenizer ids exceed the token-embedding vocabulary")
    head_dim = int(text_config.get("head_dim", 128))
    rope = text_config.get("rope_parameters", text_config.get("rope_scaling", {}))
    if rope.get("rope_type", "default") != "default":
        raise ValueError("This MiniMax text graph requires default Qwen3-VL RoPE")
    theta = np.float32(text_config.get("rope_theta", rope.get("rope_theta", 5000000.0)))
    inv = np.float32(1) / np.power(theta, np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    angles = np.arange(capacity, dtype=np.float32)[:, None] * inv[None]
    angles = np.concatenate((angles, angles), axis=-1)
    embeds = np.zeros((1, capacity, embedding.shape[1]), dtype=np.float16)
    embeds[0, : len(ids)] = embedding[ids]
    mask = np.triu(np.full((1, 1, capacity, capacity), FP16_MIN, np.float16), k=1)
    mask[..., len(ids) :] = FP16_MIN
    # Text-only mRoPE has identical positions on all three axes.
    return {
        "inputs_embeds": embeds,
        "attention_mask": mask,
        "rope_cos": np.cos(angles)[None, None].astype(np.float16),
        "rope_sin": np.sin(angles)[None, None].astype(np.float16),
        "deepstack_0": np.zeros_like(embeds),
        "deepstack_1": np.zeros_like(embeds),
        "deepstack_2": np.zeros_like(embeds),
    }


def pad_rows(values, capacity, valid=None):
    values = np.asarray(values)
    if values.ndim != 3:
        raise ValueError("Token rows must have shape [batch, sequence, channels]")
    valid = values.shape[1] if valid is None else valid
    if not 0 < valid <= values.shape[1] <= capacity:
        raise ValueError("Valid token rows must fit the graph capacity")
    # A zero residual row can overflow rsqrt with the scaled DiT epsilon.
    return np.concatenate(
        (
            values[:, :valid],
            np.repeat(values[:, valid - 1 : valid], capacity - valid, axis=1),
        ),
        axis=1,
    )


def pack_dit_tokens(text, images, profile, valid_text_tokens):
    text = pad_rows(text, profile.text_sequence_length, valid_text_tokens)
    images = pad_rows(images, profile.image_token_capacity, profile.image_tokens)
    mask = np.zeros((1, 1, 1, profile.sequence_length), np.float16)
    mask[..., valid_text_tokens : profile.text_sequence_length] = FP16_MIN
    mask[..., profile.text_sequence_length + profile.image_tokens :] = FP16_MIN
    return np.concatenate((text, images), axis=1), mask


def patchify_latents(latents):
    latents = np.asarray(latents)
    if latents.ndim != 4 or latents.shape[1] != 24 or any(side % 2 for side in latents.shape[-2:]):
        raise ValueError("Latents must be [batch,24,even_height,even_width]")
    batch, channels, height, width = latents.shape
    return (
        latents.reshape(batch, channels, height // 2, 2, width // 2, 2)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(batch, height * width // 4, channels * 4)
        .copy()
    )


def unpatchify_latents(tokens, profile):
    tokens = np.asarray(tokens)
    if tokens.ndim != 3 or tokens.shape[1] < profile.image_tokens or tokens.shape[-1] != 96:
        raise ValueError("Packed image tokens must be [batch,image_tokens,96]")
    return (
        tokens[:, : profile.image_tokens]
        .reshape(-1, profile.height // 32, profile.width // 32, 24, 2, 2)
        .transpose(0, 3, 1, 4, 2, 5)
        .reshape(-1, 24, profile.height // 16, profile.width // 16)
        .copy()
    )


def dit_rope(profile, valid_text_tokens, head_dim=128, rope_freq_dim=16, rope_theta=10000.0):
    if not 0 < valid_text_tokens <= profile.text_sequence_length:
        raise ValueError("Valid text count must fit the graph capacity")
    positions = np.zeros((profile.sequence_length, 3), np.float64)
    positions[:valid_text_tokens, 0] = np.arange(valid_text_tokens)
    positions[valid_text_tokens : profile.text_sequence_length] = positions[valid_text_tokens - 1]
    height, width = profile.height // 16, profile.width // 16
    axes = []
    for side in (height, width):
        ratio = side / math.sqrt(height * width)
        left = (1 - ratio) / 2
        axes.append(np.linspace(left, left + ratio, side // 2, endpoint=False) * 32)
    grids = np.meshgrid(*axes, indexing="ij")
    start, end = (
        profile.text_sequence_length,
        profile.text_sequence_length + profile.image_tokens,
    )
    positions[start:end, 0] = valid_text_tokens  # Never use the padded text capacity here.
    positions[start:end, 1:] = np.stack(grids, axis=-1).reshape(-1, 2)
    positions[end:] = positions[end - 1]
    inv = np.float32(1) / np.power(
        np.float32(rope_theta),
        np.arange(0, 2 * rope_freq_dim, 2, dtype=np.float32) / (2 * rope_freq_dim),
    )
    angles = (positions.astype(np.float32)[..., None] * inv).reshape(profile.sequence_length, -1)
    angles = np.concatenate((angles, angles), axis=-1)
    rotary_dim = 6 * rope_freq_dim
    angles = np.concatenate(
        (
            angles,
            np.zeros((profile.sequence_length, head_dim - rotary_dim), np.float32),
        ),
        axis=-1,
    )
    half, tail = rotary_dim // 2, (head_dim - rotary_dim) // 2
    permutation = np.concatenate(
        (
            np.arange(half),
            np.arange(rotary_dim, rotary_dim + tail),
            np.arange(half, rotary_dim),
            np.arange(rotary_dim + tail, head_dim),
        )
    )
    angles = angles[:, permutation][None, None]
    return np.cos(angles).astype(np.float16), np.sin(angles).astype(np.float16)


def timestep_features(sigma, channels=256):
    half = channels // 2
    inv = np.exp(-np.float32(math.log(10000)) * np.arange(half, dtype=np.float32) / half)
    phase = np.float32(1 - np.float32(sigma)) * inv  # Native t = 1 - sigma, with no x1000 factor.
    value = np.concatenate((np.cos(phase), np.sin(phase))).astype(np.float16)
    return np.repeat(value[None], 2, axis=0)  # Text and image use the same current timestep.


def select_pdd_velocity(all_heads, step, profile):
    all_heads = np.asarray(all_heads)
    if all_heads.shape != (1, profile.image_token_capacity, 6, 96) or not 0 <= step < 6:
        raise ValueError("DiT must return all six PDD heads at the selected image capacity")
    if not np.isfinite(all_heads).all():
        raise FloatingPointError(f"Nonfinite DiT output at PDD step {step}")
    return np.ascontiguousarray(all_heads[:, : profile.image_tokens, step], dtype=np.float32)


def denormalize_latents(latents, vae_config):
    mean = np.asarray(vae_config["latents_mean"], np.float32).reshape(1, 24, 1, 1)
    std = np.asarray(vae_config["latents_std"], np.float32).reshape(1, 24, 1, 1)
    return np.asarray(latents, np.float32) * std + mean


def pixels_to_image(sample, vae_config):
    from PIL import Image

    sample = np.asarray(sample, np.float32)
    if sample.ndim != 4 or sample.shape[0] != 1 or sample.shape[1] != 3 or not np.isfinite(sample).all():
        raise FloatingPointError("VAE output must be finite [1,3,height,width] RGB")
    mean = np.asarray(vae_config.get("pixel_mean", [0.485, 0.456, 0.406]), np.float32)[None, :, None, None]
    std = np.asarray(vae_config.get("pixel_std", [0.229, 0.224, 0.225]), np.float32)[None, :, None, None]
    pixels = (np.clip(sample * std + mean, 0, 1) * 255).astype(np.uint8)[0].transpose(1, 2, 0)
    return Image.fromarray(pixels)


def text_mrope_inputs(input_ids, embedding_rows, text_config, capacity):
    """Build chunked schema-v8 text encoder inputs with HMFP8/FP16 padding."""
    ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
    active = len(ids)
    if not 0 < active <= capacity:
        raise ValueError(f"Prompt needs {active} tokens; text capacity is {capacity}")
    hidden = int(embedding_rows.shape[-1])
    head_dim = int(text_config.get("head_dim", 128))
    half_dim = head_dim // 2
    rope = text_config.get("rope_parameters", text_config.get("rope_scaling", {}))
    theta = float(text_config.get("rope_theta", rope.get("rope_theta", 5000000.0)))
    inv = np.float32(1.0) / np.power(np.float32(theta), np.arange(0, head_dim, 2, dtype=np.float32) / head_dim)
    angles = np.arange(active, dtype=np.float32)[:, None] * inv[None]
    cos_vals = np.ones((1, 1, capacity, head_dim), dtype=np.float16)
    sin_vals = np.zeros((1, 1, capacity, head_dim), dtype=np.float16)
    cos_active = np.cos(angles).astype(np.float16)
    sin_active = np.sin(angles).astype(np.float16)
    cos_vals[0, 0, :active, :half_dim] = cos_active
    cos_vals[0, 0, :active, half_dim:] = cos_active
    sin_vals[0, 0, :active, :half_dim] = sin_active
    sin_vals[0, 0, :active, half_dim:] = sin_active

    embeds = np.zeros((1, capacity, hidden), dtype=np.float16)
    embeds[0, :active] = np.asarray(embedding_rows, dtype=np.float16)
    mask = np.zeros((1, 1, 1, capacity), dtype=np.float16)
    mask[..., :active] = np.float16(1.0)
    zeros = np.zeros_like(embeds)
    return {
        "inputs_embeds": embeds,
        "rope_cos": cos_vals,
        "rope_sin": sin_vals,
        "conditioning_mask": mask,
        "deepstack_0": zeros,
        "deepstack_1": zeros,
        "deepstack_2": zeros,
        "active_tokens": np.array([active], dtype=np.int32),
    }


def dit_rope_schema8(
    cond_tokens,
    width,
    height,
    capacity,
    head_dim=128,
    rope_freq_dim=16,
    rope_theta=10000.0,
):
    """Build packed dynamic_prefix_v1 DiT RoPE tables for schema v8 T2I."""
    target_tokens = (height // 32) * (width // 32)
    active = cond_tokens + target_tokens
    if active > capacity:
        raise ValueError(f"DiT active tokens {active} exceed capacity {capacity}")
    positions = np.zeros((active, 3), dtype=np.float64)
    positions[:cond_tokens, 0] = np.arange(cond_tokens, dtype=np.float64)

    lh, lw = height // 16, width // 16
    sqrt_area = math.sqrt(float(lh) * float(lw))
    axes = []
    for dim in (lh, lw):
        count = dim // 2
        ratio = float(dim) / sqrt_area
        left = (1.0 - ratio) / 2.0
        axes.append((left + np.arange(count, dtype=np.float64) * (ratio / count)) * 32.0)
    grids = np.meshgrid(*axes, indexing="ij")
    positions[cond_tokens:active, 0] = float(cond_tokens)
    positions[cond_tokens:active, 1:] = np.stack(grids, axis=-1).reshape(-1, 2)

    inv = np.float32(1.0) / np.power(
        np.float32(rope_theta),
        np.arange(0, 2 * rope_freq_dim, 2, dtype=np.float32) / (2 * rope_freq_dim),
    )
    angles = (positions.astype(np.float32)[..., None] * inv).reshape(active, 3 * rope_freq_dim)
    half_dim = head_dim // 2
    cos_vals = np.ones((1, 1, capacity, head_dim), dtype=np.float16)
    sin_vals = np.zeros((1, 1, capacity, head_dim), dtype=np.float16)
    c_act = np.cos(angles).astype(np.float16)
    s_act = np.sin(angles).astype(np.float16)
    width_r = 3 * rope_freq_dim
    cos_vals[0, 0, :active, :width_r] = c_act
    cos_vals[0, 0, :active, half_dim : half_dim + width_r] = c_act
    sin_vals[0, 0, :active, :width_r] = s_act
    sin_vals[0, 0, :active, half_dim : half_dim + width_r] = s_act
    return cos_vals, sin_vals


def build_adaln_selector(cond_tokens, target_tokens, capacity):
    selector = np.zeros((capacity, 6), dtype=np.float16)
    selector[:cond_tokens, 1] = np.float16(1.0)
    selector[cond_tokens : cond_tokens + target_tokens, 0] = np.float16(1.0)
    return selector
