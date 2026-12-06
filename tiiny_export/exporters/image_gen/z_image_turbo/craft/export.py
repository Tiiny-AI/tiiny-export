"""Z-Image-Turbo native Craft pipeline built on CraftExportPipeline."""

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
from tiiny_export.exporters.image_gen.z_image_turbo.craft.dynamic_transformer import build_dynamic_transformer
from tiiny_export.exporters.image_gen.z_image_turbo.craft.specs import quantization_options
from tiiny_export.exporters.image_gen.z_image_turbo.craft.text_encoder import TextConfig, build_text_encoder
from tiiny_export.exporters.image_gen.z_image_turbo.craft.transformer import TransformerConfig
from tiiny_export.exporters.image_gen.z_image_turbo.craft.vae import VAEConfig, build_vae
from tiiny_export.exporters.image_gen.z_image_turbo.craft.weights import ZImageWeightResolver


COMPONENTS = ("text_encoder", "transformer", "vae")
IMAGE_TOKEN_CAPACITIES = (6144,)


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
        flash_attention=2 if component != "vae" else 0,
        llm_opt=False,
    )


class ZImageTurboCraftPipeline(CraftExportPipeline):
    """Declare Z-Image-Turbo text_encoder, transformer, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "z_image_turbo",
        components: tuple[str, ...] = COMPONENTS,
        context_length: int = 512,
        image_token_capacities: tuple[int, ...] = IMAGE_TOKEN_CAPACITIES,
        rope_extent: tuple[int, int] = (96, 96),
        vae_tile_size: tuple[int, int] = (512, 512),
        bits: int = 8,
        weight_options: dict[str, dict[str, int]] | None = None,
        apply_fp16_weight_scaling: bool = False,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError("weight precision must be 4 or 8 bits")
        selected = tuple(components)
        caps = tuple(int(c) for c in image_token_capacities)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of text_encoder, transformer, vae")
        if not caps or len(set(caps)) != len(caps):
            raise ValueError("image_token_capacities must be nonempty and unique")
        self.components = selected
        self.context_length = int(context_length)
        self.image_token_capacities = caps
        self.rope_extent = (int(rope_extent[0]), int(rope_extent[1]))
        self.vae_tile_size = (int(vae_tile_size[0]), int(vae_tile_size[1]))
        self.bits = bits
        self.weight_options = quantization_options(int8=bits == 8) if weight_options is None else weight_options
        self.apply_fp16_weight_scaling = bool(apply_fp16_weight_scaling)

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "context_length": self.context_length,
            "image_token_capacities": list(self.image_token_capacities),
            "rope_extent": list(self.rope_extent),
            "vae_tile_size": list(self.vae_tile_size),
            "bits": self.bits,
            "weight_options": self.weight_options,
            "apply_fp16_weight_scaling": self.apply_fp16_weight_scaling,
        }

    def _build_text_encoder_spec(self) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        built = build_text_encoder(
            TextConfig.from_dict(config),
            context_length=self.context_length,
            **self.weight_options["text_encoder"],
        )
        return CraftGraphSpec(
            component="text_encoder",
            bucket="__default__",
            name=format_graph_name(self.model_name, "text_encoder", f"ctx{self.context_length}"),
            weight_group="text_encoder",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("text_encoder"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_transformer_spec(self, capacity: int) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        built = build_dynamic_transformer(
            TransformerConfig.from_dict(config),
            image_token_capacity=capacity,
            context_length=self.context_length,
            rope_extent=self.rope_extent,
            apply_fp16_weight_scaling=self.apply_fp16_weight_scaling,
            **self.weight_options["transformer"],
        )
        return CraftGraphSpec(
            component="transformer",
            bucket=f"dynamic_{capacity}",
            name=format_graph_name(self.model_name, "transformer", f"ctx{self.context_length}_dynamic_{capacity}"),
            weight_group="transformer",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("transformer"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vae_spec(self) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "vae" / "config.json").read_text(encoding="utf-8"))
        tile_h, tile_w = self.vae_tile_size
        built = build_vae(
            VAEConfig.from_dict(config),
            tile_size=self.vae_tile_size,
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
                        format_graph_name(self.model_name, "text_encoder", f"ctx{self.context_length}"),
                        self._build_text_encoder_spec,
                    )
                )
            elif component == "transformer":
                for cap in self.image_token_capacities:
                    entries.append(
                        GraphEntry(
                            format_graph_name(
                                self.model_name, "transformer", f"ctx{self.context_length}_dynamic_{cap}"
                            ),
                            lambda c=cap: self._build_transformer_spec(c),
                        )
                    )
            else:
                tile_h, tile_w = self.vae_tile_size
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}"),
                        self._build_vae_spec,
                    )
                )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> ZImageWeightResolver:
        return ZImageWeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        config = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        return {
            "token_embedding.safetensors": LookupAsset(
                source="model.embed_tokens.weight",
                shape=(int(config["vocab_size"]), int(config["hidden_size"])),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: ZImageWeightResolver,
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
    """Build and materialize Z-Image-Turbo's CraftBundle; the pipeline owns publication."""
    pipeline = ZImageTurboCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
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
    common.add_argument("--image-token-capacities", type=int, nargs="+", default=IMAGE_TOKEN_CAPACITIES)
    common.add_argument("--vae-tile-size", type=_size, default=(512, 512), metavar="HEIGHTxWIDTH")
    common.add_argument("--int8", action="store_true")
    common.add_argument("--quant-groups", type=parse_quant_groups)
    common.add_argument("--apply-fp16-weight-scaling", action="store_true")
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
    args["weight_options"] = quantization_options(
        int8=args.pop("int8"),
        quant_groups=args.pop("quant_groups"),
    )
    pipeline = ZImageTurboCraftPipeline(**args)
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
