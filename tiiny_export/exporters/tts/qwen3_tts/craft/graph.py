"""Craft graph builders for Qwen3-TTS components."""

from __future__ import annotations

from tiiny_export.exporters.common.component_spec import BucketSpec
from tiiny_export.exporters.common.craft import (
    CraftGraphSpec,
    default_cpp_v2_build_options,
    format_graph_name,
)

from ..specs import Qwen3TTSConfig
from .code_predictor import build_qwen3_tts_code_predictor
from .config import Qwen3TTSCraftConfig
from .talker import build_qwen3_tts_talker_spec
from .tokenizer_decoder import (
    build_qwen3_tts_tokenizer_decoder_spec,
    build_qwen3_tts_tokenizer_postprocessor,
)
from .tokenizer_encoder import build_qwen3_tts_tokenizer_encoder_spec


def _wrap_static_graph(component: str, spec: BucketSpec, built) -> CraftGraphSpec:
    return CraftGraphSpec(
        component=component,
        bucket=spec.key,
        name=built.name,
        weight_group=component,
        program=built.program,
        registry=built.registry,
        compile_options=default_cpp_v2_build_options(flash_attention=0),
        inputs=built.inputs,
        outputs=built.outputs,
    )


def build_talker(
    *,
    model_name: str,
    cfg: Qwen3TTSConfig,
    craft_cfg: Qwen3TTSCraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
    cache_hmfp: bool,
) -> CraftGraphSpec:
    seq_len = int(spec.params["input_sequence_length"])
    return build_qwen3_tts_talker_spec(
        craft_cfg.talker,
        graph_name=format_graph_name(model_name, "talker", f"{cfg.context_length}_{seq_len}"),
        sequence_length=seq_len,
        context_length=cfg.context_length,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        cache_hmfp=cache_hmfp,
    )


def build_codec_predictor(
    *,
    model_name: str,
    craft_cfg: Qwen3TTSCraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    built = build_qwen3_tts_code_predictor(
        craft_cfg.code_predictor,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
        graph_name=format_graph_name(model_name, "codec_predictor"),
    )
    return _wrap_static_graph("codec_predictor", spec, built)


def build_tokenizer_decoder(
    *,
    model_name: str,
    craft_cfg: Qwen3TTSCraftConfig,
    spec: BucketSpec,
    cache_capacity: int,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    code_len = int(spec.params["input_sequence_length"])
    return build_qwen3_tts_tokenizer_decoder_spec(
        craft_cfg.tokenizer_decoder,
        graph_name=format_graph_name(model_name, "tokenizer_decoder_streaming", str(code_len)),
        chunk_size=code_len,
        cache_capacity=cache_capacity,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        head_bits=quant_bits["head_bits"],
    )


def build_tokenizer_encoder(
    *,
    model_name: str,
    cfg: Qwen3TTSConfig,
    craft_cfg: Qwen3TTSCraftConfig,
    sequence_length: int,
    quant_bits: dict[str, int],
    cache_hmfp: bool,
) -> CraftGraphSpec:
    if craft_cfg.tokenizer_encoder is None:
        raise ValueError("tokenizer_encoder requested but speech_tokenizer/config.json lacks encoder_config")
    return build_qwen3_tts_tokenizer_encoder_spec(
        craft_cfg.tokenizer_encoder,
        graph_name=format_graph_name(
            model_name,
            "tokenizer_encoder",
            f"{cfg.tokenizer_encoder_context_length}_{sequence_length}",
        ),
        sequence_length=sequence_length,
        context_length=cfg.tokenizer_encoder_context_length,
        attention_bits=quant_bits["attention_bits"],
        ffn_bits=quant_bits["ffn_bits"],
        cache_hmfp=cache_hmfp,
    )


def build_tokenizer_decoder_postprocessor(
    *,
    model_name: str,
    craft_cfg: Qwen3TTSCraftConfig,
    spec: BucketSpec,
    quant_bits: dict[str, int],
) -> CraftGraphSpec:
    seq_len = int(spec.params["input_sequence_length"])
    built = build_qwen3_tts_tokenizer_postprocessor(
        craft_cfg.tokenizer_decoder,
        input_sequence_length=seq_len,
        graph_name=format_graph_name(model_name, "tokenizer_decoder_postprocessor", str(seq_len)),
        head_bits=quant_bits["bits"],
    )
    return _wrap_static_graph("tokenizer_decoder_postprocessor", spec, built)
