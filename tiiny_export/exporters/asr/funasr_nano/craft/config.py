"""SDK-free configuration dataclasses for Fun-ASR-Nano Craft export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FunASRNanoEncoderCraftConfig:
    input_dim: int = 560
    output_size: int = 512
    attention_heads: int = 4
    linear_units: int = 2048
    num_blocks: int = 50
    tp_blocks: int = 20
    kernel_size: int = 11
    adaptor_ffn_dim: int = 2048
    adaptor_llm_dim: int = 1024
    adaptor_n_layer: int = 2
    adaptor_heads: int = 8
    adaptor_block_ffn_dim: int = 256
    layer_norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.output_size // self.attention_heads

    @property
    def adaptor_head_dim(self) -> int:
        return self.adaptor_llm_dim // self.adaptor_heads


@dataclass(frozen=True)
class FunASRNanoLLMCraftConfig:
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    vocab_size: int = 151936
    attention_bias: bool = False

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> FunASRNanoLLMCraftConfig:
        cfg_path = Path(model_dir) / "Qwen3-0.6B" / "config.json"
        if not cfg_path.is_file():
            return cls()
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        hidden = int(raw.get("hidden_size", 1024))
        heads = int(raw.get("num_attention_heads", 16))
        return cls(
            hidden_size=hidden,
            intermediate_size=int(raw.get("intermediate_size", 3072)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 28)),
            num_attention_heads=heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", 8)),
            head_dim=int(raw.get("head_dim", hidden // heads)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            vocab_size=int(raw.get("vocab_size", 151936)),
            attention_bias=bool(raw.get("attention_bias", False)),
        )


@dataclass(frozen=True)
class FunASRNanoCraftConfig:
    encoder: FunASRNanoEncoderCraftConfig
    llm: FunASRNanoLLMCraftConfig

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> FunASRNanoCraftConfig:
        return cls(
            encoder=FunASRNanoEncoderCraftConfig(),
            llm=FunASRNanoLLMCraftConfig.from_model_dir(model_dir),
        )
