"""MiniCPM-OCR unified Craft pipeline covering vision_encoder and hybrid GDN llm."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tiiny_export.core.diagnostics import run_context
from tiiny_export.core.quantization import parse_quant_groups
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    CraftWeightResolver,
    LookupAsset,
    default_llm_build_options,
    format_graph_name,
    materialize_lookup_assets,
    token_embedding_asset,
)
from tiiny_export.exporters.llm.minicpmv4_6.craft.graph import MiniCPMV46Graph, MiniCPMV46Precision
from tiiny_export.exporters.llm.minicpmv4_6.craft.model import MiniCPMV46CraftConfig

from .vision import MiniCPMOcrVisionConfig, MiniCPMOcrVisionGraph


if TYPE_CHECKING:
    import tiiny_ir as tir


ALL_COMPONENTS: tuple[str, ...] = ("vision_encoder", "llm")


def load_minicpm_ocr_llm_config(model_dir: str | Path) -> MiniCPMV46CraftConfig:
    """Parse MiniCPM-OCR's qwen3_5_text backbone into the shared hybrid GDN Craft config."""
    raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    if raw.get("model_type") != "minicpm_ocr":
        raise ValueError(f"{model_dir}: expected model_type='minicpm_ocr', got {raw.get('model_type')!r}")
    text = raw.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != "qwen3_5_text":
        raise ValueError(f"{model_dir}: MiniCPM-OCR requires a dense qwen3_5_text text_config")
    if text.get("attention_bias", False) or not text.get("attn_output_gate", True):
        raise ValueError("MiniCPM-OCR requires bias-free attention with its output gate")
    rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"unsupported MiniCPM-OCR rope_type={rope.get('rope_type')!r}")
    head_dim = int(text["head_dim"])
    partial_rotary_factor = float(rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 1.0)))
    rotary_dim = int(head_dim * partial_rotary_factor)
    return MiniCPMV46CraftConfig(
        hidden_size=int(text["hidden_size"]),
        intermediate_size=int(text["intermediate_size"]),
        num_hidden_layers=int(text["num_hidden_layers"]),
        num_attention_heads=int(text["num_attention_heads"]),
        num_key_value_heads=int(text["num_key_value_heads"]),
        head_dim=head_dim,
        rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
        vocab_size=int(text["vocab_size"]),
        max_position_embeddings=int(text["max_position_embeddings"]),
        rope_theta=float(rope.get("rope_theta", 10000000.0)),
        rotary_dim=rotary_dim,
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", text.get("tie_word_embeddings", False))),
        hidden_act=str(text.get("hidden_act", "silu")),
        layer_types=tuple(text.get("layer_types", ())),
        linear_num_key_heads=int(text["linear_num_key_heads"]),
        linear_num_value_heads=int(text["linear_num_value_heads"]),
        linear_key_head_dim=int(text["linear_key_head_dim"]),
        linear_value_head_dim=int(text["linear_value_head_dim"]),
        linear_conv_kernel_dim=int(text["linear_conv_kernel_dim"]),
        full_attention_interval=int(text.get("full_attention_interval", 4)),
    )


class MiniCPMOcrCraftPipeline(CraftExportPipeline):
    """Declare MiniCPM-OCR SigLIP vision_encoder and hybrid GDN llm Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        context_length: int = 65536,
        input_sequence_lengths: Sequence[int] = (256, 1),
        vision_patch_capacities: Sequence[int] = (1024, 2048),
        components: Sequence[str] = ALL_COMPONENTS,
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        cache_hmfp: bool = True,
        expected_num_layers: int | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        unknown = [name for name in selected if name not in ALL_COMPONENTS]
        if not selected or unknown:
            raise ValueError(f"unsupported MiniCPM-OCR Craft components: {selected!r}")
        self.components = selected
        self.context_length = int(context_length)
        self.input_sequence_lengths = tuple(int(v) for v in input_sequence_lengths)
        self.vision_patch_capacities = tuple(int(v) for v in vision_patch_capacities)
        self.int8 = bool(int8)
        self.quant_groups = quant_groups
        self.cache_hmfp = bool(cache_hmfp)
        self.expected_num_layers = expected_num_layers

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "context_length": self.context_length,
            "input_sequence_lengths": list(self.input_sequence_lengths),
            "vision_patch_capacities": list(self.vision_patch_capacities),
            "components": list(self.components),
            "int8": self.int8,
            "quant_groups": self.quant_groups,
            "cache_hmfp": self.cache_hmfp,
            "expected_num_layers": self.expected_num_layers,
        }

    @cached_property
    def vision_config(self) -> MiniCPMOcrVisionConfig:
        return MiniCPMOcrVisionConfig.from_model_dir(self.model_dir)

    @cached_property
    def llm_config(self) -> MiniCPMV46CraftConfig:
        cfg = load_minicpm_ocr_llm_config(self.model_dir)
        cfg.validate(context_length=self.context_length, sequence_lengths=self.input_sequence_lengths)
        if self.expected_num_layers is not None and cfg.num_hidden_layers != self.expected_num_layers:
            raise ValueError(f"checkpoint has {cfg.num_hidden_layers} layers, expected {self.expected_num_layers}")
        return cfg

    @cached_property
    def llm_precision(self) -> MiniCPMV46Precision:
        return MiniCPMV46Precision.from_quant(
            int8=self.int8,
            quant_groups=self.quant_groups,
            cache_hmfp=self.cache_hmfp,
        )

    @property
    def vision_bits(self) -> Literal[4, 8] | None:
        return 8 if self.int8 else None

    def _vision_compile_options(self) -> tir.BuildOptions:
        import tiiny_ir as tir

        return tir.BuildOptions(
            ncore=2,
            jobs=8,
            codegen_backend="cpp-v2",
            subgraph_repeat_hint=self.vision_config.num_hidden_layers,
            opt_level=2,
            subgraph_level=0,
        )

    def _llm_compile_options(self) -> tir.BuildOptions:
        return default_llm_build_options(
            num_layers=self.llm_config.num_hidden_layers,
            cache_hmfp=self.cache_hmfp,
            opt_level=2,
            subgraph_level=0,
            loop_layout=None,
        )

    def build_graphs(self) -> list[CraftGraphSpec]:
        specs: list[CraftGraphSpec] = []
        if "vision_encoder" in self.components:
            opts = self._vision_compile_options()
            for capacity in self.vision_patch_capacities:
                built = MiniCPMOcrVisionGraph(
                    self.vision_config,
                    capacity=capacity,
                    attention_bits=self.vision_bits,
                    ffn_bits=self.vision_bits,
                ).build()
                specs.append(
                    CraftGraphSpec(
                        component="vision_encoder",
                        bucket=capacity,
                        name=format_graph_name(self.model_name, "vision_encoder", f"p{capacity}"),
                        weight_group="vision_encoder",
                        program=built.program,
                        registry=built.registry,
                        compile_options=opts,
                    )
                )
        if "llm" in self.components:
            opts = self._llm_compile_options()
            for seq_len in self.input_sequence_lengths:
                built = MiniCPMV46Graph(
                    self.llm_config,
                    seq_len,
                    self.context_length,
                    self.llm_precision,
                ).build()
                specs.append(
                    CraftGraphSpec(
                        component="llm",
                        bucket=seq_len,
                        name=format_graph_name(self.model_name, "llm", f"ctx{self.context_length}_s{seq_len}"),
                        weight_group="llm",
                        program=built.program,
                        registry=built.registry,
                        compile_options=opts,
                    )
                )
        return specs

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "llm" not in self.components:
            return {}
        return token_embedding_asset(
            vocab_size=self.llm_config.vocab_size,
            hidden_size=self.llm_config.hidden_size,
            source="model.language_model.embed_tokens.weight",
        )

    def materialize_assets(
        self,
        weight_group: str,
        resolver: CraftWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        if weight_group != "llm":
            return {}
        lookups = self.lookup_assets()
        if not lookups:
            return {}
        written = materialize_lookup_assets(resolver, lookups, bundle_root)
        return {"llm": written}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    context_length: int = 65536,
    input_sequence_lengths: Sequence[int] = (256, 1),
    vision_patch_capacities: Sequence[int] = (1024, 2048),
    components: Sequence[str] = ALL_COMPONENTS,
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    cache_hmfp: bool = True,
    expected_num_layers: int | None = None,
    debug_dir: str | None = None,
) -> Any:
    """Build and materialize MiniCPM-OCR's CraftBundle."""
    pipeline = MiniCPMOcrCraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        context_length=context_length,
        input_sequence_lengths=input_sequence_lengths,
        vision_patch_capacities=vision_patch_capacities,
        components=components,
        int8=int8,
        quant_groups=quant_groups,
        cache_hmfp=cache_hmfp,
        expected_num_layers=expected_num_layers,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None) -> Any:
    parser = argparse.ArgumentParser(description="Inspect or compile MiniCPM-OCR native Craft graphs")
    parser.add_argument("action", choices=("mlir", "compile"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name")
    parser.add_argument("--cache-dir")
    parser.add_argument("--context-length", type=int, default=65536)
    parser.add_argument("--input-sequence-lengths", type=int, nargs="+", default=(256, 1))
    parser.add_argument("--vision-patch-capacities", type=int, nargs="+", default=(1024, 2048))
    parser.add_argument("--components", nargs="+", default=ALL_COMPONENTS, choices=ALL_COMPONENTS)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--quant-groups", type=parse_quant_groups)
    parser.add_argument("--cache-hmfp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--emit-ir", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--max-concurrent", type=int, default=1)
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir)
    cache_dir = args.cache_dir or str(output_dir / "cache")
    model_name = args.model_name or Path(args.model_dir).resolve().name
    pipeline = MiniCPMOcrCraftPipeline(
        model_dir=args.model_dir,
        model_name=model_name,
        context_length=args.context_length,
        input_sequence_lengths=tuple(args.input_sequence_lengths),
        vision_patch_capacities=tuple(args.vision_patch_capacities),
        components=tuple(args.components),
        int8=args.int8,
        quant_groups=args.quant_groups,
        cache_hmfp=args.cache_hmfp,
    )
    with run_context(output_dir, {"action": args.action, "cache_dir": cache_dir}, max_concurrent=args.max_concurrent):
        if args.action == "mlir":
            return pipeline.export_mlir(output_dir)
        _, compiled, _ = pipeline.compile(
            cache_dir=cache_dir,
            debug_dir=output_dir / "ir",
            max_concurrent=args.max_concurrent,
            emit_ir=args.emit_ir,
        )
        return compiled


if __name__ == "__main__":
    main()
