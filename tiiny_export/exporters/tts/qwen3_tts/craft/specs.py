"""SDK-free component specs, CraftBuildGroups, and runtime asset extraction for Qwen3-TTS."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tiiny_export.core.quantization import resolve_component_quantization
from tiiny_export.exporters.common.component_spec import (
    BucketSpec,
    ComponentSpec,
    CraftBuildGroup,
)
from tiiny_export.exporters.common.craft.dynamic import make_craft_bundle_exporter

from ..specs import (
    ALL_QWEN3_TTS_CRAFT_COMPONENTS,
    MODELS,
    Qwen3TTSConfig,
    build_cpu_onnx_specs,
    craft_components_for_config,
)


_export_bundle = make_craft_bundle_exporter("tiiny_export.exporters.tts.qwen3_tts.craft.export")


def quantization_options(
    *,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
    int8: bool | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve Qwen3-TTS per-component SSFP weights/activations (verified default: W8A16)."""
    if weight_bits is None and int8 is not None:
        weight_bits = 8 if int8 else 4
    return resolve_component_quantization(
        components=ALL_QWEN3_TTS_CRAFT_COMPONENTS,
        attention_components=("talker", "codec_predictor", "tokenizer_decoder", "tokenizer_encoder"),
        default_weight_bits=8,
        default_act_bits=16,
        weight_bits=weight_bits,
        act_bits=act_bits,
        quant_groups=quant_groups,
    )


def component_bucket_specs(cfg: Qwen3TTSConfig) -> dict[str, tuple[BucketSpec, ...]]:
    """Return canonical Craft bucket specs matching Qwen3-TTS runtime expectations."""
    buckets: dict[str, tuple[BucketSpec, ...]] = {
        "talker": tuple(
            BucketSpec(key=seq_len, params={"input_sequence_length": seq_len})
            for seq_len in cfg.input_sequence_lengths
        ),
        "codec_predictor": (BucketSpec(key="__default__"),),
        "tokenizer_decoder": tuple(
            BucketSpec(key=code_len, params={"input_sequence_length": code_len})
            for code_len in cfg.tokenizer_input_code_lengths
        ),
        "tokenizer_decoder_postprocessor": (
            BucketSpec(
                key="__default__",
                params={"input_sequence_length": cfg.tokenizer_postprocessor_input_sequence_length},
            ),
        ),
    }
    if cfg.model_type == "voice_clone":
        buckets["tokenizer_encoder"] = (BucketSpec(key="__default__", params={"input_sequence_length": 256}),)
    return buckets


def build_component_specs(cfg: Qwen3TTSConfig, *, tokenizer_dir: str) -> list[ComponentSpec]:
    """Declare Qwen3-TTS NPU Craft components while preserving unchanged CPU ONNX helpers."""
    buckets = component_bucket_specs(cfg)
    specs = [
        ComponentSpec(
            name=name,
            kind="craft",
            export_fn=None,
            buckets=buckets[name],
        )
        for name in craft_components_for_config(cfg)
    ]
    specs.extend(build_cpu_onnx_specs(cfg, tokenizer_dir=tokenizer_dir))
    return specs


def _open_safetensors(root: Path):
    """Return a callable ``(tensor_name) -> torch.Tensor`` supporting single and sharded safetensors."""
    from safetensors import safe_open

    single = root / "model.safetensors"
    handles: list[Any] = []
    if single.is_file():
        handle = safe_open(str(single), framework="pt", device="cpu")
        handles.append(handle)
        return handle.get_tensor, handles

    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing model.safetensors or model.safetensors.index.json under {root}")
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    shard_handles: dict[str, Any] = {}

    def read(name: str) -> Any:
        shard = weight_map[name]
        handle = shard_handles.get(shard)
        if handle is None:
            handle = safe_open(str(root / shard), framework="pt", device="cpu")
            shard_handles[shard] = handle
            handles.append(handle)
        return handle.get_tensor(name)

    return read, handles


def export_runtime_assets(
    model_dir: str | Path,
    tokenizer_dir: str | Path,
    output_dir: str | Path,
    cfg: Qwen3TTSConfig,
) -> list[Path]:
    """Extract embedding safetensors runtime assets without tracing or ONNX export."""
    import torch
    from safetensors.torch import save_file

    model_root = Path(model_dir)
    tok_root = Path(tokenizer_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    raw_model = json.loads((model_root / "config.json").read_text(encoding="utf-8"))
    raw_tok = json.loads((tok_root / "config.json").read_text(encoding="utf-8"))
    num_steps = int(raw_model["talker_config"]["code_predictor_config"].get("num_code_groups", 16)) - 1
    num_quantizers = int(raw_tok["decoder_config"].get("num_quantizers", 16))

    read_model, model_handles = _open_safetensors(model_root)
    read_tok, tok_handles = _open_safetensors(tok_root)
    written: list[Path] = []
    try:
        codec_emb = read_model("talker.model.codec_embedding.weight").detach().cpu().half().contiguous()
        codec_path = out_root / cfg.embedding_names["codec_embedding"]
        save_file({"weight": codec_emb}, str(codec_path))
        written.append(codec_path)

        text_emb = read_model("talker.model.text_embedding.weight").detach().cpu().float()
        w1 = read_model("talker.text_projection.linear_fc1.weight").detach().cpu().float()
        b1 = read_model("talker.text_projection.linear_fc1.bias").detach().cpu().float()
        w2 = read_model("talker.text_projection.linear_fc2.weight").detach().cpu().float()
        b2 = read_model("talker.text_projection.linear_fc2.bias").detach().cpu().float()
        h1 = torch.nn.functional.linear(text_emb, w1, b1)
        proj_emb = torch.nn.functional.linear(torch.nn.functional.silu(h1), w2, b2).half().contiguous()
        proj_path = out_root / cfg.embedding_names["proj_embedding"]
        save_file({"weight": proj_emb}, str(proj_path))
        written.append(proj_path)

        pred_state = {
            f"{i}.weight": (
                read_model(f"talker.code_predictor.model.codec_embedding.{i}.weight").detach().cpu().half().contiguous()
            )
            for i in range(num_steps)
        }
        pred_path = out_root / cfg.embedding_names["codec_predictor_embedding"]
        save_file(pred_state, str(pred_path))
        written.append(pred_path)

        def _codebook(prefix: str) -> torch.Tensor:
            emb_sum = read_tok(f"{prefix}.embedding_sum").detach().cpu()
            usage = read_tok(f"{prefix}.cluster_usage").detach().cpu().float().clamp(min=1e-5)[:, None]
            return (emb_sum.float() / usage).to(emb_sum.dtype).contiguous()

        first_path = out_root / cfg.embedding_names["speech_embedding_first"]
        save_file(
            {"first_0.weight": _codebook("decoder.quantizer.rvq_first.vq.layers.0._codebook")},
            str(first_path),
        )
        written.append(first_path)

        rest_state = {
            f"rest_{i}.weight": _codebook(f"decoder.quantizer.rvq_rest.vq.layers.{i}._codebook")
            for i in range(num_quantizers - 1)
        }
        rest_path = out_root / cfg.embedding_names["speech_embedding_rest"]
        save_file(rest_state, str(rest_path))
        written.append(rest_path)
    finally:
        for handle in (*model_handles, *tok_handles):
            close = getattr(handle, "close", None)
            if callable(close):
                close()
    return written


def build_groups(
    cfg: Qwen3TTSConfig,
    *,
    model_type: str,
    tokenizer_dir: str,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
) -> list[CraftBuildGroup]:
    """Build CraftBuildGroup declarations for Qwen3-TTS NPU components."""
    quantization_options(weight_bits=weight_bits, act_bits=act_bits, quant_groups=quant_groups)
    tok_cfg = str(Path(tokenizer_dir) / "config.json")
    return [
        CraftBuildGroup(
            name=name,
            components=(name,),
            export_fn=_export_bundle,
            params={
                "model_type": model_type,
                "tokenizer_dir": tokenizer_dir,
                "components": (name,),
                "context_length": cfg.context_length,
                "input_sequence_lengths": cfg.input_sequence_lengths,
                "tokenizer_input_code_lengths": cfg.tokenizer_input_code_lengths,
                "tokenizer_encoder_context_length": cfg.tokenizer_encoder_context_length,
                "tokenizer_postprocessor_input_sequence_length": cfg.tokenizer_postprocessor_input_sequence_length,
                "weight_bits": weight_bits,
                "act_bits": act_bits,
                "quant_groups": quant_groups,
            },
            checkpoint_configs=("config.json", tok_cfg),
        )
        for name in craft_components_for_config(cfg)
    ]


__all__ = [
    "ALL_QWEN3_TTS_CRAFT_COMPONENTS",
    "MODELS",
    "build_component_specs",
    "build_groups",
    "component_bucket_specs",
    "craft_components_for_config",
    "export_runtime_assets",
    "quantization_options",
]
