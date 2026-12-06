"""CPU request preparation for MOSS Image static HMM graphs."""

import numpy as np
import torch
import torch.nn.functional as F


def dit_rope(latent_height, latent_width, valid_text_length, text_bucket, head_dim=128, base=10000.0):
    bands_count = head_dim // 8
    exponent = torch.arange(bands_count, dtype=torch.float32) / bands_count
    bands = 1 / (base**exponent)
    h, w = torch.meshgrid(torch.arange(latent_height), torch.arange(latent_width), indexing="ij")
    image = torch.stack((torch.zeros_like(h), torch.full_like(h, valid_text_length), h, w), -1).flatten(0, 1).float()
    image[:, 2] -= (latent_height - 1) / 2
    image[:, 3] -= (latent_width - 1) / 2
    text = torch.zeros(text_bucket, 4, dtype=torch.float32)
    text[:valid_text_length, 1] = torch.arange(valid_text_length)
    phase = (torch.cat((image, text), 0).unsqueeze(-1) * bands).flatten(-2)
    cos = torch.cat((phase.cos(), phase.cos()), -1)[None, :, None]
    sin = torch.cat((phase.sin(), phase.sin()), -1)[None, :, None]
    return cos.half().numpy(), sin.half().numpy()


def text_encoder_inputs(input_ids, token_embedding, config, bucket):
    ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
    length = len(ids)
    if not 0 < length <= bucket:
        raise ValueError(f"Text length {length} does not fit bucket {bucket}")
    embeds = np.zeros((1, bucket, config["hidden_size"]), dtype=np.float16)
    embeds[0, :length] = token_embedding[ids]
    valid = np.zeros((1, bucket), dtype=np.float16)
    valid[:, :length] = 1
    rope = config.get("rope_parameters") or config
    theta = float(rope.get("rope_theta", config.get("rope_theta", 1000000.0)))
    partial = float(rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 0.25)))
    dim = int(config.get("rotary_dim", round(config["head_dim"] * partial)))
    frequency = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    # Text-only Qwen mRoPE has the same positions on all three coordinate axes.
    phase = torch.arange(bucket, dtype=torch.float32)[:, None] * frequency[None]
    phase = torch.cat((phase, phase), -1)
    return dict(
        inputs_embeds=embeds,
        linear_attn_mask=valid,
        cos=phase.cos()[None, None].half().numpy(),
        sin=phase.sin()[None, None].half().numpy(),
    )


def schedule(steps, shift=5.0, training_shift=1.0, training_steps=1000):
    if steps < 1 or shift <= 0 or training_shift <= 0:
        raise ValueError("Steps and scheduler shifts must be positive")

    def grid(count, value):
        lower = value / (training_steps + value - 1)
        values = torch.linspace(1, lower, count)
        return value * values / (1 + (value - 1) * values)

    sigmas = grid(steps, shift)
    training = grid(training_steps, training_shift).flip(0)
    upper = torch.searchsorted(training, sigmas).clamp(max=training_steps - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper)
    sigmas = torch.unique_consecutive(training[nearest])
    return (sigmas * training_steps).numpy(), torch.cat((sigmas, torch.zeros(1))).numpy()


class TimestepEmbedding:
    def __init__(self, path):
        weights = np.load(path)
        self.weights = {name: torch.from_numpy(weights[name]).half() for name in weights.files}

    @torch.inference_mode()
    def __call__(self, timestep):
        half = self.weights["0.weight"].shape[1] // 2
        frequency = 10000 ** (-torch.arange(half, dtype=torch.float64) / half)
        phase = torch.tensor(float(timestep), dtype=torch.float32).double() * frequency
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float()[None].half()
        hidden = F.linear(embedding, self.weights["0.weight"], self.weights["0.bias"])
        return F.linear(F.silu(hidden), self.weights["2.weight"], self.weights["2.bias"]).numpy()
