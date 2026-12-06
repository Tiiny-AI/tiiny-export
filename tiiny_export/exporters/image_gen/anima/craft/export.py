"""Anima native Craft pipeline built on CraftExportPipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import tiiny_ir as tir

from tiiny_craft.weights.registry import BindingRegistry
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
from tiiny_export.exporters.image_gen.anima.craft.dynamic_transformer import build_dynamic_transformer
from tiiny_export.exporters.image_gen.anima.craft.specs import quantization_options
from tiiny_export.exporters.image_gen.anima.craft.text_encoder import (
    AdapterConfig,
    TextConfig,
    build_text_encoder,
)
from tiiny_export.exporters.image_gen.anima.craft.transformer import (
    DEFAULT_STREAM_SCALE,
    TransformerConfig,
)
from tiiny_export.exporters.image_gen.anima.craft.vae import VAEConfig, build_vae
from tiiny_export.exporters.image_gen.anima.craft.weights import AnimaWeightResolver


COMPONENTS = ("text_encoder", "transformer", "vae")
IMAGE_TOKEN_CAPACITIES = (6144,)
MAX_POSITION_SIZE = (1536, 1536)


def build_options(component: str) -> tir.BuildOptions:
    if component not in COMPONENTS:
        raise ValueError(f"unknown component: {component}")
    return tir.BuildOptions(
        ncore=2,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=16,
        codegen_backend="cpp-v2",
        flash_attention=0 if component == "vae" else 2,
        llm_opt=False,
    )


class AnimaCraftPipeline(CraftExportPipeline):
    """Declare Anima text_encoder, transformer, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "anima",
        components: tuple[str, ...] = COMPONENTS,
        context_length: int = 512,
        input_sequence_length: int = 512,
        image_token_capacities: tuple[int, ...] = IMAGE_TOKEN_CAPACITIES,
        max_position_size: tuple[int, int] = MAX_POSITION_SIZE,
        vae_tile_sizes: tuple[tuple[int, int], ...] = ((512, 512),),
        stream_scale: float = DEFAULT_STREAM_SCALE,
        bits: int = 8,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError("weight precision must be 4 or 8 bits")
        selected = tuple(components)
        caps = tuple(int(c) for c in image_token_capacities)
        max_pos = (int(max_position_size[0]), int(max_position_size[1]))
        tiles = tuple((int(h), int(w)) for h, w in vae_tile_sizes)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of Anima components")
        if not caps or len(set(caps)) != len(caps) or any(c <= 0 or c % 64 for c in caps):
            raise ValueError("image_token_capacities must be nonempty, unique positive multiples of 64")
        if not tiles or len(set(tiles)) != len(tiles):
            raise ValueError("vae_tile_sizes must be nonempty and unique")
        self.components = selected
        self.context_length = int(context_length)
        self.input_sequence_length = int(input_sequence_length)
        self.image_token_capacities = caps
        self.max_position_size = max_pos
        self.vae_tile_sizes = tiles
        self.stream_scale = float(stream_scale)
        self.bits = bits
        self.weight_options = quantization_options(int8=bits == 8) if weight_options is None else weight_options

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "context_length": self.context_length,
            "input_sequence_length": self.input_sequence_length,
            "image_token_capacities": list(self.image_token_capacities),
            "max_position_size": list(self.max_position_size),
            "vae_tile_sizes": [list(size) for size in self.vae_tile_sizes],
            "stream_scale": self.stream_scale,
            "bits": self.bits,
            "weight_options": self.weight_options,
        }

    def _build_text_encoder_spec(self) -> CraftGraphSpec:
        text_cfg = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        tr_cfg = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        built = build_text_encoder(
            TextConfig.from_dict(text_cfg),
            AdapterConfig.from_dict(tr_cfg),
            context_length=self.context_length,
            input_sequence_length=self.input_sequence_length,
            **self.weight_options["text_encoder"],
        )
        return CraftGraphSpec(
            component="text_encoder",
            bucket="__default__",
            name=format_graph_name(
                self.model_name, "text_encoder", f"ctx{self.context_length}_seq{self.input_sequence_length}"
            ),
            weight_group="text_encoder",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("text_encoder"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_transformer_spec(self, image_token_capacity: int) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        built = build_dynamic_transformer(
            TransformerConfig.from_dict(config),
            image_token_capacity=image_token_capacity,
            max_position_size=self.max_position_size,
            context_length=self.context_length,
            stream_scale=self.stream_scale,
            **self.weight_options["transformer"],
        )
        return CraftGraphSpec(
            component="transformer",
            bucket=f"dynamic_{image_token_capacity}",
            name=format_graph_name(
                self.model_name, "transformer", f"ctx{self.context_length}_dynamic_{image_token_capacity}"
            ),
            weight_group="transformer",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("transformer"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vae_spec(self, tile_h: int, tile_w: int) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "vae" / "config.json").read_text(encoding="utf-8"))
        built = build_vae(
            VAEConfig.from_dict(config),
            tile_size=(tile_h, tile_w),
            **self.weight_options["vae"],
        )
        return CraftGraphSpec(
            component="vae",
            bucket=f"{tile_w}:{tile_h}",
            name=format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}"),
            weight_group="vae",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("vae"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "text_encoder":
                entries.append(
                    GraphEntry(
                        format_graph_name(
                            self.model_name, "text_encoder", f"ctx{self.context_length}_seq{self.input_sequence_length}"
                        ),
                        self._build_text_encoder_spec,
                    )
                )
            elif component == "transformer":
                for capacity in self.image_token_capacities:
                    entries.append(
                        GraphEntry(
                            format_graph_name(
                                self.model_name, "transformer", f"ctx{self.context_length}_dynamic_{capacity}"
                            ),
                            lambda c=capacity: self._build_transformer_spec(c),
                        )
                    )
            else:
                for tile_h, tile_w in self.vae_tile_sizes:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}"),
                            lambda th=tile_h, tw=tile_w: self._build_vae_spec(th, tw),
                        )
                    )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> AnimaWeightResolver:
        return AnimaWeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        text_cfg = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        tr_cfg = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        return {
            "qwen_token_embedding.safetensors": LookupAsset(
                source="embed_tokens.weight",
                shape=(int(text_cfg["vocab_size"]), int(text_cfg["hidden_size"])),
            ),
            "t5xxl_token_embedding.safetensors": LookupAsset(
                source="llm_adapter.embed.weight",
                shape=(int(tr_cfg.get("adapter_vocab_size", 32128)), int(tr_cfg.get("adapter_dim", 1024))),
            ),
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: AnimaWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        if weight_group != "text_encoder":
            return {}
        return {"text_encoder": materialize_lookup_assets(resolver, self.lookup_assets(), bundle_root)}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options,
):
    """Build and materialize Anima's CraftBundle; the pipeline owns publication."""
    pipeline = AnimaCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def _size(value: str) -> tuple[int, int]:
    try:
        height, width = (int(part) for part in value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected HEIGHTxWIDTH") from error
    if min(height, width) <= 0 or height % 16 or width % 16:
        raise argparse.ArgumentTypeError("dimensions must be positive multiples of 16")
    return height, width


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-dir", required=True)
    common.add_argument("--output-dir", required=True)
    common.add_argument("--model-name")
    common.add_argument("--components", nargs="+", choices=COMPONENTS, default=COMPONENTS)
    common.add_argument("--context-length", type=int, default=512)
    common.add_argument("--input-sequence-length", type=int, default=512)
    common.add_argument(
        "--image-token-capacities",
        type=int,
        nargs="+",
        default=IMAGE_TOKEN_CAPACITIES,
        metavar="TOKENS",
    )
    common.add_argument("--max-position-size", type=_size, default=MAX_POSITION_SIZE, metavar="HEIGHTxWIDTH")
    common.add_argument("--vae-tile-sizes", type=_size, nargs="+", default=((512, 512),), metavar="HEIGHTxWIDTH")
    common.add_argument("--int8", action="store_true")
    common.add_argument("--quant-groups", type=parse_quant_groups)
    common.add_argument("--emit-ir", choices=("auto", "always", "never"), default="auto")
    common.add_argument("--max-concurrent", type=int, default=2, help="Maximum independent graph compiler processes")
    common.add_argument("--cache-dir")
    commands.add_parser("mlir", parents=[common], help="Emit verified MLIR without reading model parameters")
    commands.add_parser("compile", parents=[common], help="Compile representative graph parameters")
    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    output_dir = Path(args.pop("output_dir"))
    cache_dir = args.pop("cache_dir") or str(output_dir / "cache")
    limit = args.pop("max_concurrent")
    emit_ir = args.pop("emit_ir")
    if limit < 0:
        parser.error("--max-concurrent must be nonnegative")
    args["model_name"] = args["model_name"] or Path(args["model_dir"]).resolve().name
    args["components"] = tuple(args["components"])
    args["image_token_capacities"] = tuple(args["image_token_capacities"])
    args["vae_tile_sizes"] = tuple(args["vae_tile_sizes"])
    args["weight_options"] = quantization_options(
        int8=args.pop("int8"),
        quant_groups=args.pop("quant_groups"),
    )
    pipeline = AnimaCraftPipeline(**args)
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
        print(f"Compiled {len(compiled)} graphs to {output_dir}", flush=True)


if __name__ == "__main__":
    main()
