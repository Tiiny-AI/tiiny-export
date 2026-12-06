"""Host-side ABI for text encoding, packed DiT conditioning and flow-map sampling.

Projected text already includes txt_in / residual_scale. Never scale it a second
time. Padding to graph capacity is distinct from the source's 80-token text pad.
"""

import math
from collections.abc import Callable

import torch


def timestep_frequency(t: torch.Tensor) -> torch.Tensor:
    frequencies = torch.exp(-math.log(10000) * torch.arange(128, device=t.device, dtype=torch.float32) / 128)
    angles = t.float().reshape(-1, 1) * 1000 * frequencies
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


def flow_schedule(steps: int = 16, alpha: float = 6.93) -> torch.Tensor:
    if steps <= 0 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("steps and alpha must be positive and finite")
    t = torch.linspace(1, 0, steps + 1, dtype=torch.float32)
    return alpha * t / (1 + (alpha - 1) * t)


def image_ids(height: int, width: int, reference_index: int | None = None) -> torch.Tensor:
    if min(height, width) <= 0 or height % 16 or width % 16:
        raise ValueError("Image dimensions must be positive multiples of 16")
    y, x = torch.meshgrid(torch.arange(height // 16), torch.arange(width // 16), indexing="ij")
    ids = torch.zeros(y.numel(), 4)
    ids[:, 1], ids[:, 2] = y.flatten() * 0.5, x.flatten() * 0.5
    if reference_index is not None:
        if not 0 <= reference_index < 10:
            raise ValueError("At most ten reference images are supported")
        ids[:, 3] = -(reference_index + 1)
    return ids


def rope_from_ids(ids: torch.Tensor, *, dtype: torch.dtype = torch.float16) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute four-axis DiT RoPE on the host; return [1, tokens, 1, 128]."""
    coefficients = 10000 ** (-torch.arange(0, 32, 2, device=ids.device, dtype=torch.float64) / 32)
    angles = (ids.double().unsqueeze(-1) * coefficients).flatten(-2)
    # All 64 real components precede all 64 imaginary components. Q/K weights
    # and norm weights are permuted into this layout once during export.
    return tuple(torch.cat((value, value), -1).to(dtype)[None, :, None, :] for value in (angles.cos(), angles.sin()))


def key_mask(capacity: int, valid: int, *, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    if not 0 < valid <= capacity:
        raise ValueError(f"Valid token count {valid} exceeds capacity {capacity}, or is empty")
    mask = torch.full((1, 1, 1, capacity), torch.finfo(dtype).min, dtype=dtype)
    mask[..., :valid] = 0
    return mask


def prepare_text_inputs(tokenizer, prompt: str, embedding: torch.Tensor, capacity: int = 1024) -> tuple[dict, int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    tokens = tokenizer(text, return_tensors="pt", truncation=False)["input_ids"][0]
    if tokens.numel() > capacity:
        raise ValueError(f"Caption needs {tokens.numel()} tokens; text graph supports {capacity}")
    logical_length = min(math.ceil(tokens.numel() / 80) * 80, capacity)
    ids = torch.full((capacity,), tokenizer.pad_token_id, dtype=torch.long)
    ids[: tokens.numel()] = tokens
    positions = torch.ones(capacity, dtype=torch.float64)
    positions[: tokens.numel()] = torch.arange(tokens.numel())
    frequencies = 5000000 ** (-torch.arange(0, 128, 2, dtype=torch.float64) / 128)
    angles = positions[:, None] * frequencies
    rotary = torch.cat((angles, angles), -1)
    valid_keys = torch.arange(capacity)[None, :] < tokens.numel()
    causal = torch.arange(capacity)[:, None] >= torch.arange(capacity)[None, :]
    mask = torch.where(valid_keys & causal, 0.0, torch.finfo(torch.float16).min).half()[None, None]
    return {
        "input_embeds": embedding.cpu()[ids].to(torch.float16)[None],
        "rope_cos": rotary.cos().half()[None, None],
        "rope_sin": rotary.sin().half()[None, None],
        "attention_mask": mask,
    }, logical_length


def encode_prompt(
    run_text_encoder: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    tokenizer,
    prompt: str,
    embedding: torch.Tensor,
    capacity: int = 1024,
) -> torch.Tensor:
    inputs, logical_length = prepare_text_inputs(tokenizer, prompt, embedding, capacity)
    projected = run_text_encoder(inputs)
    if projected.shape != (1, capacity, 3072):
        raise ValueError("Text backend output must have shape [1, capacity, 3072]")
    projected = projected[:, :logical_length].cpu().half().contiguous()
    if not torch.isfinite(projected).all():
        raise FloatingPointError("Nonfinite text encoder output")
    return projected


def packed_image_tokens(latents: torch.Tensor) -> torch.Tensor:
    if latents.ndim != 4 or latents.shape[:2] != (1, 128):
        raise ValueError("VAE output must have shape [1, 128, height/16, width/16]")
    return latents.permute(0, 2, 3, 1).reshape(1, -1, 128).contiguous()


def decoder_latents(tokens: torch.Tensor, *, width: int, height: int) -> torch.Tensor:
    image_ids(height, width)
    if tokens.shape != (1, width * height // 256, 128):
        raise ValueError("DiT tokens do not match the requested decoder image size")
    return tokens.reshape(1, height // 16, width // 16, 128).permute(0, 3, 1, 2).half().contiguous()
