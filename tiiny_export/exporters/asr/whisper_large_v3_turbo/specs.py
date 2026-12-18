"""Component specs and export topology for Whisper-large-v3-turbo.

Whisper-large-v3-turbo is an encoder-decoder ASR model: a 32-layer audio encoder
plus a 4-layer decoder with cross attention.  The encoder always consumes a
fixed 30-second log-mel window (3000 frames -> 1500 valid positions, padded to
1536 for the NPU); only the decoder needs prefill/decode buckets.
"""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.component_spec import ComponentSpec


WHISPER_ENCODER_POSITIONS = 1536
WHISPER_DECODER_CACHE_LENGTH = 512
WHISPER_DECODER_PREFILL_LENGTHS = (256,)
WHISPER_DECODER_DECODE_LENGTH = 1

ENCODER_INPUT_NAMES = ["hidden_states", "attention_mask"]
DECODER_TEMPLATE_INPUT_NAMES = ["inputs_embeds", "past_seq_length", "current_input_length"]
DECODER_ONNX_PREFIX_INPUT_NAMES = ["input_1", "valid_length", "current_length"]
DECODER_OUTPUT_NAMES = ["logits"]


def encoder_output_names(decoder_layer_num: int) -> list[str]:
    """Encoder hidden states followed by every cross-attention key and value."""
    return (
        ["encoder_hidden_states"]
        + [f"cross_key_{index}" for index in range(decoder_layer_num)]
        + [f"cross_value_{index}" for index in range(decoder_layer_num)]
    )


def decoder_extra_input_names(decoder_layer_num: int) -> list[str]:
    """Cross-attention inputs appended after the KV cache entries."""
    return (
        [f"cross_key_{index}" for index in range(decoder_layer_num)]
        + [f"cross_value_{index}" for index in range(decoder_layer_num)]
        + ["cross_attention_mask"]
    )


def decoder_onnx_input_names(decoder_layer_num: int) -> list[str]:
    """Decoder graph inputs in order."""
    return (
        list(DECODER_ONNX_PREFIX_INPUT_NAMES)
        + [f"model_layers_{index}_self_attn_kcache_input" for index in range(decoder_layer_num)]
        + [f"model_layers_{index}_self_attn_vcache_input" for index in range(decoder_layer_num)]
        + decoder_extra_input_names(decoder_layer_num)
    )


@dataclass(frozen=True)
class WhisperExportConfig:
    model_dir: str
    encoder_layer_num: int
    decoder_layer_num: int
    encoder_positions: int
    decoder_cache_length: int
    decoder_prefill_lengths: tuple[int, ...]
    decoder_decode_length: int
    encoder_int8: bool
    decoder_int8: bool
    embeddings: dict[str, str]


MODELS: dict[str, WhisperExportConfig] = {
    "whisper_large_v3_turbo": WhisperExportConfig(
        model_dir="openai/whisper-large-v3-turbo",
        encoder_layer_num=32,
        decoder_layer_num=4,
        encoder_positions=WHISPER_ENCODER_POSITIONS,
        decoder_cache_length=WHISPER_DECODER_CACHE_LENGTH,
        decoder_prefill_lengths=WHISPER_DECODER_PREFILL_LENGTHS,
        decoder_decode_length=WHISPER_DECODER_DECODE_LENGTH,
        encoder_int8=True,
        decoder_int8=True,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}


def decoder_input_sequence_lengths(cfg: WhisperExportConfig) -> tuple[int, ...]:
    return cfg.decoder_prefill_lengths + (cfg.decoder_decode_length,)


def _export_encoder_conv(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    validate: bool = True,
) -> str:
    from .whisper_conv_cpu_export import export_component

    return export_component(
        model_dir=model_dir,
        model_name=model_name,
        output_dir=output_dir,
        validate=validate,
    )


def build_cpu_onnx_specs() -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="encoder_conv",
            kind="cpu_onnx",
            export_fn=_export_encoder_conv,
            params={"validate": True},
        )
    ]


__all__ = [
    "DECODER_ONNX_PREFIX_INPUT_NAMES",
    "DECODER_OUTPUT_NAMES",
    "DECODER_TEMPLATE_INPUT_NAMES",
    "ENCODER_INPUT_NAMES",
    "MODELS",
    "WHISPER_DECODER_CACHE_LENGTH",
    "WHISPER_DECODER_DECODE_LENGTH",
    "WHISPER_DECODER_PREFILL_LENGTHS",
    "WHISPER_ENCODER_POSITIONS",
    "WhisperExportConfig",
    "build_cpu_onnx_specs",
    "decoder_extra_input_names",
    "decoder_input_sequence_lengths",
    "decoder_onnx_input_names",
    "encoder_output_names",
]
