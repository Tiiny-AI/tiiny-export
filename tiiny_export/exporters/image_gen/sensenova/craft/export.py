"""Export and compile SenseNova Craft graphs under one shared unified_model weight package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import tiiny_ir as tir
from safetensors.torch import save_file

from tiiny_export.core.diagnostics import run_context
from tiiny_export.core.io import write_json
from tiiny_export.core.quantization import parse_quant_groups
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    GraphEntry,
    LookupAsset,
    format_graph_name,
    materialize_lookup_assets,
)
from tiiny_export.exporters.image_gen.sensenova.craft.dynamic_model import build_dynamic_image_llm
from tiiny_export.exporters.image_gen.sensenova.craft.model import (
    SenseNovaModelConfig,
    build_image_condition_prefill,
    build_rotary_embeddings,
    build_text_llm,
)
from tiiny_export.exporters.image_gen.sensenova.craft.specs import NPU_COMPONENTS, quantization_options
from tiiny_export.exporters.image_gen.sensenova.craft.weights import SenseNovaWeightResolver


DEFAULT_COMPONENTS = ("text_prefill", "text_decode", "image_condition_prefill", "image_llm_core")
DEFAULT_IMAGE_BUCKETS = (4608,)


def build_options(component: str) -> tir.BuildOptions:
    if component not in NPU_COMPONENTS:
        raise ValueError(f"unknown SenseNova component: {component}")
    return tir.BuildOptions(
        ncore=2,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=16,
        codegen_backend="cpp-v2",
        flash_attention=2,
    )


class SenseNovaCraftPipeline(CraftExportPipeline):
    """Declare SenseNova unified_model Craft graphs (text prefill/decode, condition prefill, image MoT)."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "sensenova_u1_5_8b_mot_sft",
        components: tuple[str, ...] = DEFAULT_COMPONENTS,
        text_sequence_length: int = 256,
        condition_sequence_length: int = 1024,
        cache_capacity: int = 12288,
        max_image_tokens: int = 4224,
        image_buckets: tuple[int, ...] = DEFAULT_IMAGE_BUCKETS,
        use_pixel_head: bool = True,
        bits: int = 8,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError("weight precision must be 4 or 8 bits")
        selected = tuple(components)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(NPU_COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of SenseNova NPU components")
        buckets = tuple(int(cap) for cap in image_buckets)
        if not buckets or len(set(buckets)) != len(buckets):
            raise ValueError("image_buckets must be nonempty and unique")
        self.components = selected
        self.text_sequence_length = int(text_sequence_length)
        self.condition_sequence_length = int(condition_sequence_length)
        self.cache_capacity = int(cache_capacity)
        self.max_image_tokens = int(max_image_tokens)
        self.image_buckets = buckets
        self.use_pixel_head = bool(use_pixel_head)
        self.bits = bits
        self.weight_options = quantization_options(int8=bits == 8) if weight_options is None else weight_options

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "text_sequence_length": self.text_sequence_length,
            "condition_sequence_length": self.condition_sequence_length,
            "cache_capacity": self.cache_capacity,
            "max_image_tokens": self.max_image_tokens,
            "image_buckets": list(self.image_buckets),
            "use_pixel_head": self.use_pixel_head,
            "bits": self.bits,
            "weight_options": self.weight_options,
        }

    def _load_model_config(self) -> SenseNovaModelConfig:
        raw = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        return SenseNovaModelConfig.from_dict(raw)

    def _build_text_spec(self, component: str, seq_len: int) -> CraftGraphSpec:
        cfg = self._load_model_config()
        built = build_text_llm(
            cfg,
            component=component,
            sequence_length=seq_len,
            cache_capacity=self.cache_capacity,
            **self.weight_options[component],
        )
        return CraftGraphSpec(
            component=component,
            bucket="__default__",
            name=format_graph_name(self.model_name, built.name),
            weight_group="unified_model",
            program=built.program,
            registry=built.registry,
            compile_options=build_options(component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_condition_spec(self) -> CraftGraphSpec:
        cfg = self._load_model_config()
        built = build_image_condition_prefill(
            cfg,
            sequence_length=self.condition_sequence_length,
            cache_capacity=self.cache_capacity,
            **self.weight_options["image_condition_prefill"],
        )
        return CraftGraphSpec(
            component="image_condition_prefill",
            bucket="__default__",
            name=format_graph_name(self.model_name, built.name),
            weight_group="unified_model",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("image_condition_prefill"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_image_spec(self, component: str, capacity: int) -> CraftGraphSpec:
        cfg = self._load_model_config()
        built = build_dynamic_image_llm(
            cfg,
            component=component,
            image_token_capacity=capacity,
            cache_capacity=self.cache_capacity,
            export_core=component == "image_llm_core",
            **self.weight_options[component],
        )
        return CraftGraphSpec(
            component=component,
            bucket=capacity,
            name=format_graph_name(self.model_name, built.name),
            weight_group="unified_model",
            program=built.program,
            registry=built.registry,
            compile_options=build_options(component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "text_prefill":
                entries.append(
                    GraphEntry(
                        format_graph_name(
                            self.model_name, f"text_prefill_{self.cache_capacity}_{self.text_sequence_length}"
                        ),
                        lambda seq=self.text_sequence_length: self._build_text_spec("text_prefill", seq),
                    )
                )
            elif component == "text_decode":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"text_decode_{self.cache_capacity}_1"),
                        lambda: self._build_text_spec("text_decode", 1),
                    )
                )
            elif component == "image_condition_prefill":
                entries.append(
                    GraphEntry(
                        format_graph_name(
                            self.model_name,
                            f"image_condition_prefill_{self.cache_capacity}_{self.condition_sequence_length}",
                        ),
                        self._build_condition_spec,
                    )
                )
            elif component in ("image_llm_core", "denoiser"):
                for cap in self.image_buckets:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, f"{component}_{cap}_cacheconcat"),
                            lambda comp=component, c=cap: self._build_image_spec(comp, c),
                        )
                    )
        return entries

    def create_resolver(self, weight_group: str, registry, params_cache_dir: Path):
        del weight_group
        return SenseNovaWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        cfg = self._load_model_config()
        return {
            "token_embedding.safetensors": LookupAsset(
                "language_model.model.embed_tokens.weight",
                (cfg.vocab_size, cfg.hidden_size),
            )
        }

    def materialize_assets(self, weight_group: str, resolver, bundle_root: Path) -> dict[str, dict[str, str]]:
        if weight_group != "unified_model":
            return {}
        root = Path(bundle_root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        written = materialize_lookup_assets(resolver, self.lookup_assets(), root)
        cfg = self._load_model_config()
        max_len = self.cache_capacity + max(self.max_image_tokens, max(self.image_buckets))
        rotary = build_rotary_embeddings(cfg, max_sequence_length=max_len)
        save_file(rotary, str(root / "rotary_embedding.safetensors"))
        written["rotary_embedding.safetensors"] = "rotary_embedding.safetensors"
        return {self.components[0]: written}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options,
):
    """Build and materialize SenseNova's unified_model CraftBundle; the pipeline owns publication."""
    pipeline = SenseNovaCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect or compile SenseNova Craft graphs; "
            "use tiiny-export for runtime packages"
        )
    )
    commands = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-dir", required=True)
    common.add_argument("--output-dir", required=True)
    common.add_argument("--model-name", default="sensenova_u1_5_8b_mot_sft")
    common.add_argument("--components", nargs="+", choices=NPU_COMPONENTS, default=list(DEFAULT_COMPONENTS))
    common.add_argument("--text-sequence-length", type=int, default=256)
    common.add_argument("--condition-sequence-length", type=int, default=1024)
    common.add_argument("--cache-capacity", type=int, default=12288)
    common.add_argument("--max-image-tokens", type=int, default=4224)
    common.add_argument("--image-buckets", nargs="+", type=int, default=list(DEFAULT_IMAGE_BUCKETS))
    common.add_argument("--int8", action="store_true")
    common.add_argument("--quant-groups", type=parse_quant_groups)
    common.add_argument("--emit-ir", choices=("auto", "always", "never"), default="auto")
    common.add_argument("--max-concurrent", type=int, default=1)
    common.add_argument("--cache-dir")
    commands.add_parser("mlir", parents=[common])
    commands.add_parser("compile", parents=[common])
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    output_dir = Path(args.pop("output_dir"))
    cache_dir = args.pop("cache_dir") or str(output_dir / "cache")
    limit = args.pop("max_concurrent")
    emit_ir = args.pop("emit_ir")
    int8 = args.pop("int8")
    quant_groups = args.pop("quant_groups")
    weight_options = quantization_options(int8=int8, quant_groups=quant_groups)
    pipeline = SenseNovaCraftPipeline(
        **args,
        use_pixel_head="image_llm_core" in args["components"],
        bits=8 if int8 else 4,
        weight_options=weight_options,
    )
    with run_context(output_dir, {"action": action, "cache_dir": cache_dir, **args}, max_concurrent=limit):
        if action == "mlir":
            document = pipeline.export_mlir(output_dir)
            print(f"Exported {len(document['graphs'])} graphs to {output_dir}", flush=True)
            return
        _, compiled, _ = pipeline.compile(
            cache_dir=cache_dir,
            debug_dir=output_dir / "ir",
            max_concurrent=limit,
            emit_ir=emit_ir,
        )
        write_json(
            output_dir / "compile.json",
            {"graphs": [{"name": graph.name, "report": graph.report} for graph in compiled]},
        )


if __name__ == "__main__":
    main()
