"""Component specs and export topology for FunASR Nano."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FunASRConfig:
    model_dir: str
    audio_encoder_layer_num: int
    llm_layer_num: int
    audio_encoder_input_sequence_lengths: tuple[int, ...]
    llm_max_sequence_length: int
    llm_input_sequence_lengths: tuple[int, ...]
    audio_encoder_int8: bool
    llm_int8: bool
    embeddings: dict[str, str]


MODELS: dict[str, FunASRConfig] = {
    "funasr_nano": FunASRConfig(
        model_dir="FunAudioLLM/Fun-ASR-Nano-2512",
        audio_encoder_layer_num=32,
        llm_layer_num=28,
        audio_encoder_input_sequence_lengths=(128, 256, 512, 1024, 2048),
        llm_max_sequence_length=8192,
        llm_input_sequence_lengths=(256, 1),
        audio_encoder_int8=True,
        llm_int8=True,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
    "funasr_nano_mlt": FunASRConfig(
        model_dir="FunAudioLLM/Fun-ASR-MLT-Nano-2512",
        audio_encoder_layer_num=32,
        llm_layer_num=28,
        audio_encoder_input_sequence_lengths=(128, 256, 512, 1024, 2048),
        llm_max_sequence_length=8192,
        llm_input_sequence_lengths=(256, 1),
        audio_encoder_int8=True,
        llm_int8=True,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}
