"""Export specifications for Nemotron-3.5-Transcribe."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tiiny_export.exporters.common.component_spec import AssetSpec, BucketSpec, ComponentSpec


MODEL_TYPE = "nemotron3_5_transcribe_30b_a4b"
GRAPH_COMPONENTS = ("asr_encoder", "diar_encoder", "fusion", "llm", "diar_streaming", "timestamp_head")


@dataclass(frozen=True)
class TranscribeConfig:
    model_dir: str = "nvidia/Nemotron-3.5-Transcribe-30B-A4B"
    context_length: int = 65536
    input_sequence_lengths: tuple[int, ...] = (256, 2)
    mel_buckets: tuple[int, ...] = (512, 1024, 2048, 3072)
    max_audio_seconds: float = 30.0
    streaming_buckets: tuple[int, ...] = (256, 512, 896)
    streaming_asr_length: int = 640
    streaming_fusion_length: int = 512
    asr_encoder_layer_num: int = 32
    diar_encoder_layer_num: int = 31
    llm_layer_num: int = 52
    asr_encoder_hidden_size: int = 1280
    asr_encoder_num_heads: int = 10
    asr_encoder_rotary_dim: int = 64
    diar_encoder_hidden_size: int = 512
    diar_encoder_num_heads: int = 8
    diar_encoder_rotary_dim: int = 64
    fusion_input_hidden_size: int = 1280


MODELS = {MODEL_TYPE: TranscribeConfig()}


def component_lengths(cfg: TranscribeConfig, kind: str) -> tuple[int, ...]:
    if kind == "llm":
        return cfg.input_sequence_lengths
    if kind == "diar_streaming":
        return cfg.streaming_buckets
    lengths = tuple(x // 8 for x in cfg.mel_buckets)
    if kind in ("asr_encoder", "timestamp_head"):
        return lengths + (cfg.streaming_asr_length,)
    if kind == "fusion":
        return lengths + (cfg.streaming_fusion_length,)
    return lengths


def _export_diar_head(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
) -> str:
    from .transcribe_diar_head_export import export_component

    return export_component(
        model_dir=model_dir,
        model_name=model_name,
        output_dir=output_dir,
    )


def build_cpu_onnx_and_runtime_specs() -> list[ComponentSpec]:
    return [
        ComponentSpec(
            name="diar_head",
            kind="cpu_onnx",
            export_fn=_export_diar_head,
            buckets=(BucketSpec(key="dynamic"),),
        ),
        ComponentSpec(
            name="request",
            kind="runtime",
            assets=(
                AssetSpec("token_embedding.safetensors", required=True),
                AssetSpec("audio_runtime.safetensors", required=True),
                AssetSpec("timestamp_config.json", required=True),
                AssetSpec("alignment_tokenizer/tokenizer.json", required=True),
                AssetSpec("alignment_tokenizer/tokenizer_config.json", required=True),
                AssetSpec(str(Path(__file__).with_name("runtime.py")), "transcribe_runtime.py", required=True),
                AssetSpec(str(Path(__file__).with_name("NOTICE.txt")), "NOTICE.transcribe.txt", required=True),
                AssetSpec(str(Path(__file__).with_name("LICENSE.nemo.txt")), "LICENSE.nemo.txt", required=True),
            ),
        ),
    ]
