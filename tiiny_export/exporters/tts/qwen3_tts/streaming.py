"""Streaming tokenizer decoder configuration and ABI metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import ceil, prod


INPUT_NAMES = [
    "code_embeds",
    "attention_mask",
    "valid_length",
    "current_length",
    *[name for i in range(8) for name in (f"past_key_{i}", f"past_value_{i}")],
    "pre_conv_cache",
    "upsample_cache_0",
    "upsample_cache_1",
]
OUTPUT_NAMES = [
    "hidden_states",
    "next_pre_conv_cache",
    "next_upsample_cache_0",
    "next_upsample_cache_1",
]


@dataclass(frozen=True)
class StreamingDecoderConfig:
    chunk_size: int
    num_layers: int
    num_heads: int
    head_dim: int
    sliding_window: int
    cache_capacity: int
    codebook_count: int
    embedding_dim: int
    codebook_dim: int
    latent_dim: int
    upsampling_ratios: tuple[int, int]
    max_position_embeddings: int
    max_attention_length: int = 72
    pre_conv_history: int = 2
    convnext_history: int = 6
    postprocessor_overlap: int = 32
    waveform_upsample: int = 480

    def __post_init__(self):
        if self.num_layers != 8:
            raise ValueError("Streaming LLMCache ABI requires eight decoder transformer layers")
        if self.chunk_size < 1 or not 0 < self.sliding_window <= self.max_attention_length:
            raise ValueError("max_attention_length must cover the positive native sliding window")
        width = ceil((self.max_attention_length + self.chunk_size - 1) / 16) * 16
        if self.cache_capacity < width or self.cache_capacity % 64:
            raise ValueError("cache_capacity must cover the attention view and be 64-aligned")

    @classmethod
    def from_decoder(cls, decoder, chunk_size=16, max_attention_length=72, cache_capacity=2048):
        config = decoder.config
        rope = getattr(config, "rope_scaling", None)
        if rope and rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("Streaming runtime currently supports default RoPE only")
        if getattr(config, "partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("Streaming runtime requires full-head RoPE")
        if config.sliding_window is None or config.sliding_window < 1 or chunk_size < 1:
            raise ValueError("Streaming decoder requires a positive sliding window and chunk size")
        if len(config.upsampling_ratios) != 2:
            raise ValueError("Streaming runtime requires two feature upsampling stages")
        if tuple(config.upsample_rates) != (8, 5, 4, 3):
            raise ValueError("The 32-frame postprocessor overlap requires the standard (8, 5, 4, 3) vocoder")
        if decoder.upsample[0][1].dwconv.padding != decoder.upsample[1][1].dwconv.padding:
            raise ValueError("Streaming runtime requires matching ConvNeXt history lengths")
        if config.num_hidden_layers != 8:
            raise ValueError("Streaming LLMCache ABI requires eight decoder transformer layers")
        if max_attention_length < config.sliding_window:
            raise ValueError("max_attention_length must cover the native sliding window")
        return cls(
            chunk_size,
            config.num_hidden_layers,
            config.num_key_value_heads,
            decoder.pre_transformer.layers[0].self_attn.head_dim,
            config.sliding_window,
            cache_capacity,
            config.num_quantizers,
            config.codebook_dim // 2,
            config.codebook_dim,
            config.latent_dim,
            tuple(config.upsampling_ratios),
            config.max_position_embeddings,
            max_attention_length=max_attention_length,
            pre_conv_history=decoder.pre_conv.padding,
            convnext_history=decoder.upsample[0][1].dwconv.padding,
            waveform_upsample=prod(config.upsample_rates),
        )

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        values = {field.name: data[field.name] for field in fields(cls)}
        values["upsampling_ratios"] = tuple(values["upsampling_ratios"])
        return cls(**values)
