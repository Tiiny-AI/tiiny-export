"""Component specs for MOSS-Transcribe-Diarize."""

from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.component_spec import ComponentSpec


@dataclass(frozen=True)
class MossTranscribeDiarizeExportConfig:
    model_dir: str
    encoder_layer_num: int
    encoder_transformer_sequence_lengths: tuple[int, ...]
    llm_layer_num: int
    llm_max_sequence_length: int
    llm_input_sequence_lengths: tuple[int, ...]
    encoder_int8: bool
    llm_int8: bool
    embeddings: dict[str, str]


MODELS: dict[str, MossTranscribeDiarizeExportConfig] = {
    "moss_transcribe_diarize": MossTranscribeDiarizeExportConfig(
        model_dir="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        encoder_layer_num=24,
        encoder_transformer_sequence_lengths=(256, 512, 1024, 1536),
        llm_layer_num=28,
        llm_max_sequence_length=8192,
        llm_input_sequence_lengths=(512, 1),
        encoder_int8=True,
        llm_int8=True,
        embeddings={"token_embedding.safetensors": "token_embedding.safetensors"},
    ),
}


def _export_encoder_conv(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    validate: bool = True,
) -> str:
    from .moss_audio_conv_cpu_export import export_component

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
