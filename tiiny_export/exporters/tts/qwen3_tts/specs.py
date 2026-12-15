"""Component specs and export topology for Qwen3-TTS."""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.component_spec import ComponentSpec


ALL_QWEN3_TTS_CRAFT_COMPONENTS: tuple[str, ...] = (
    "talker",
    "codec_predictor",
    "tokenizer_decoder",
    "tokenizer_encoder",
    "tokenizer_decoder_postprocessor",
)


@dataclass(frozen=True)
class Qwen3TTSConfig:
    model_dir: str
    context_length: int
    num_code_group: int
    talker_num_layer: int
    support_intruct: bool
    model_type: str
    codec_predictor_num_layer: int
    input_sequence_lengths: tuple[int, ...]
    tokenizer_input_code_lengths: tuple[int, ...]
    tokenizer_postprocessor_input_sequence_length: int
    tokenizer_encoder_context_length: int | None
    export_components: tuple[str, ...]
    embedding_names: dict[str, str]


_BASE_EMBEDDINGS = {
    "proj_embedding": "proj_embedding.safetensors",
    "codec_embedding": "codec_embedding.safetensors",
    "codec_predictor_embedding": "codec_predictor_embedding.safetensors",
    "speech_embedding_first": "speech_embedding_first.safetensors",
    "speech_embedding_rest": "speech_embedding_rest.safetensors",
}

SPEAKER_EMBEDDING_INPUT_SEQUENCE_LENGTH = 32000

_VOICE_CLONE_COMPONENTS = (
    "talker",
    "codec_predictor",
    "tokenizer_decoder",
    "tokenizer_encoder",
    "tokenizer_decoder_postprocessor",
    "tokenizer_encoder_cpu",
    "speaker_embedding_cpu",
)

_DESIGN_COMPONENTS = (
    "talker",
    "codec_predictor",
    "tokenizer_decoder",
    "tokenizer_decoder_postprocessor",
)


MODELS: dict[str, Qwen3TTSConfig] = {
    "qwen3_tts_0.6b_base": Qwen3TTSConfig(
        model_dir="Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        context_length=8192,
        num_code_group=16,
        talker_num_layer=28,
        support_intruct=False,
        model_type="voice_clone",
        codec_predictor_num_layer=5,
        input_sequence_lengths=(256, 1),
        tokenizer_input_code_lengths=(16,),
        tokenizer_postprocessor_input_sequence_length=96,
        tokenizer_encoder_context_length=2048,
        export_components=_VOICE_CLONE_COMPONENTS,
        embedding_names=_BASE_EMBEDDINGS,
    ),
    "qwen3_tts_1.7b_base": Qwen3TTSConfig(
        model_dir="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        context_length=8192,
        num_code_group=16,
        talker_num_layer=28,
        codec_predictor_num_layer=5,
        support_intruct=True,
        model_type="voice_clone",
        input_sequence_lengths=(256, 1),
        tokenizer_input_code_lengths=(16,),
        tokenizer_postprocessor_input_sequence_length=96,
        tokenizer_encoder_context_length=2048,
        export_components=_VOICE_CLONE_COMPONENTS,
        embedding_names=_BASE_EMBEDDINGS,
    ),
    "qwen3_tts_1.7b_voice_design": Qwen3TTSConfig(
        model_dir="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        context_length=8192,
        num_code_group=16,
        talker_num_layer=28,
        codec_predictor_num_layer=5,
        support_intruct=True,
        model_type="voice_design",
        input_sequence_lengths=(256, 1),
        tokenizer_input_code_lengths=(16,),
        tokenizer_postprocessor_input_sequence_length=96,
        tokenizer_encoder_context_length=None,
        export_components=_DESIGN_COMPONENTS,
        embedding_names=_BASE_EMBEDDINGS,
    ),
    "qwen3_tts_0.6b_custom_voice": Qwen3TTSConfig(
        model_dir="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        context_length=8192,
        num_code_group=16,
        talker_num_layer=28,
        codec_predictor_num_layer=5,
        support_intruct=False,
        model_type="custom_voice",
        input_sequence_lengths=(256, 1),
        tokenizer_input_code_lengths=(16,),
        tokenizer_postprocessor_input_sequence_length=96,
        tokenizer_encoder_context_length=None,
        export_components=_DESIGN_COMPONENTS,
        embedding_names=_BASE_EMBEDDINGS,
    ),
    "qwen3_tts_1.7b_custom_voice": Qwen3TTSConfig(
        model_dir="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        context_length=8192,
        num_code_group=16,
        talker_num_layer=28,
        codec_predictor_num_layer=5,
        support_intruct=True,
        model_type="custom_voice",
        input_sequence_lengths=(256, 1),
        tokenizer_input_code_lengths=(16,),
        tokenizer_postprocessor_input_sequence_length=96,
        tokenizer_encoder_context_length=None,
        export_components=_DESIGN_COMPONENTS,
        embedding_names=_BASE_EMBEDDINGS,
    ),
}


def craft_components_for_config(cfg: Qwen3TTSConfig) -> tuple[str, ...]:
    """Return NPU Craft component names enabled for the given Qwen3-TTS variant."""
    if cfg.model_type == "voice_clone":
        return ALL_QWEN3_TTS_CRAFT_COMPONENTS
    return (
        "talker",
        "codec_predictor",
        "tokenizer_decoder",
        "tokenizer_decoder_postprocessor",
    )


def _export_tokenizer_encoder_cpu(**kwargs) -> str:
    from .cpu_onnx import export_tokenizer_encoder_cpu

    return export_tokenizer_encoder_cpu(**kwargs)


def _export_tokenizer_encoder_head_cpu(**kwargs) -> str:
    from .cpu_onnx import export_tokenizer_encoder_head_cpu

    return export_tokenizer_encoder_head_cpu(**kwargs)


def _export_speaker_embedding_cpu(**kwargs) -> str:
    from .cpu_onnx import export_speaker_embedding_cpu

    return export_speaker_embedding_cpu(**kwargs)


def build_cpu_onnx_specs(cfg: Qwen3TTSConfig, *, tokenizer_dir: str) -> list[ComponentSpec]:
    specs: list[ComponentSpec] = []
    has = set(cfg.export_components)

    if "tokenizer_encoder_cpu" in has:
        specs.extend(
            [
                ComponentSpec(
                    name="tokenizer_encoder_cpu",
                    kind="cpu_onnx",
                    export_fn=_export_tokenizer_encoder_cpu,
                    params={"model_dir": tokenizer_dir},
                ),
                ComponentSpec(
                    name="tokenizer_encoder_head_cpu",
                    kind="cpu_onnx",
                    export_fn=_export_tokenizer_encoder_head_cpu,
                    params={"model_dir": tokenizer_dir},
                ),
            ]
        )

    if "speaker_embedding_cpu" in has:
        specs.append(
            ComponentSpec(
                name="speaker_embedding_cpu",
                kind="cpu_onnx",
                export_fn=_export_speaker_embedding_cpu,
                params={"input_sequence_length": SPEAKER_EMBEDDING_INPUT_SEQUENCE_LENGTH},
            )
        )

    return specs
