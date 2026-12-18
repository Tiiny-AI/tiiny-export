"""Component specs and export topology for Qwen3-ASR."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Qwen3ASRConfig:
    model_dir: str
    encoder_layer_num: int
    llm_layer_num: int
    encoder_input_sequence_lengths: tuple[int, ...]
    llm_max_sequence_length: int
    llm_input_sequence_lengths: tuple[int, ...]
    encoder_int8: bool
    llm_int8: bool
    llm_num_logits_to_keep: int
    embeddings: dict[str, str]


_DEFAULT_EMBEDDINGS = {
    "token_embedding.safetensors": "token_embedding.safetensors",
    "korean_dict_jieba.dict": "korean_dict_jieba.dict",
}


MODELS: dict[str, Qwen3ASRConfig] = {
    "qwen3_asr_0.6b": Qwen3ASRConfig(
        model_dir="Qwen/Qwen3-ASR-0.6B",
        encoder_layer_num=18,
        llm_layer_num=28,
        encoder_input_sequence_lengths=(400, 800, 1600, 3200, 6400),
        llm_max_sequence_length=8192,
        llm_input_sequence_lengths=(256, 1),
        encoder_int8=True,
        llm_int8=True,
        llm_num_logits_to_keep=1,
        embeddings=_DEFAULT_EMBEDDINGS,
    ),
    "qwen3_asr_1.7b": Qwen3ASRConfig(
        model_dir="Qwen/Qwen3-ASR-1.7B",
        encoder_layer_num=24,
        llm_layer_num=28,
        encoder_input_sequence_lengths=(400, 800, 1600, 3200, 6400),
        llm_max_sequence_length=8192,
        llm_input_sequence_lengths=(256, 1),
        encoder_int8=True,
        llm_int8=True,
        llm_num_logits_to_keep=1,
        embeddings=_DEFAULT_EMBEDDINGS,
    ),
    "qwen3_forcedaligner_0.6b": Qwen3ASRConfig(
        model_dir="Qwen/Qwen3-ForcedAligner-0.6B",
        encoder_layer_num=24,
        llm_layer_num=28,
        encoder_input_sequence_lengths=(400, 800, 1600, 3200, 6400),
        llm_max_sequence_length=8192,
        llm_input_sequence_lengths=(256,),
        encoder_int8=True,
        llm_int8=True,
        llm_num_logits_to_keep=0,
        embeddings=_DEFAULT_EMBEDDINGS,
    ),
}
