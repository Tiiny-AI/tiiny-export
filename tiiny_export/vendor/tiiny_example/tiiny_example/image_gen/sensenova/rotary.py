import torch
from safetensors.torch import load_file


class RotaryEmbedding:
    def __init__(self, path):
        tables = load_file(str(path))
        self.cos_time, self.sin_time = tables["cos_embedding"], tables["sin_embedding"]
        self.cos_spatial, self.sin_spatial = (
            tables["cos_embedding_hw"],
            tables["sin_embedding_hw"],
        )

    def image(self, length, h, w, capacity):
        cos, sin = self.cos_time, self.sin_time
        ch, sh = self.cos_spatial, self.sin_spatial
        count = h * w
        rows = torch.arange(h).repeat_interleave(w)
        cols = torch.arange(w).repeat(h)
        temporal = torch.full((count,), length, dtype=torch.long)
        half = ch.shape[-1] // 2
        result = []
        for time, spatial in [(cos, ch), (sin, sh)]:
            rh, rw = spatial[:, :, rows], spatial[:, :, cols]
            packed = torch.cat([rh[..., :half], rw[..., :half], rh[..., half:], rw[..., half:]], dim=-1)
            value = torch.cat([time[:, :, temporal], packed], dim=-1).reshape(1, 1, 2 * count, -1)
            shape = (1, 1, 2 * capacity, value.shape[-1])
            output = torch.ones(shape) if time is cos else torch.zeros(shape)
            output[:, :, : 2 * count] = value
            result.append(output)
        return result
