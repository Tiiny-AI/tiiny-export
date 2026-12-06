"""Flux.2 native Craft pipeline built on CraftExportPipeline."""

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
from tiiny_export.exporters.image_gen.flux.craft.dynamic_transformer import build_dynamic_transformer
from tiiny_export.exporters.image_gen.flux.craft.specs import quantization_options
from tiiny_export.exporters.image_gen.flux.craft.text_encoder import TextConfig, build_text_encoder
from tiiny_export.exporters.image_gen.flux.craft.transformer import TransformerConfig
from tiiny_export.exporters.image_gen.flux.craft.vae import VAEConfig, build_vae_decoder, build_vae_encoder
from tiiny_export.exporters.image_gen.flux.craft.weights import FluxWeightResolver


COMPONENTS = ("text_encoder", "transformer", "vae", "vae_encoder")
TOKEN_BUCKETS = (11776,)
VAE_TILE_SIZES = ((512, 512), (768, 768))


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
        flash_attention=0 if component in ("vae", "vae_encoder") else 2,
        llm_opt=False,
    )


class FluxCraftPipeline(CraftExportPipeline):
    """Declare Flux.2 text_encoder, transformer, vae, and vae_encoder Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "flux.2_klein_4b",
        components: tuple[str, ...] = COMPONENTS,
        context_length: int = 512,
        token_buckets: tuple[int, ...] = TOKEN_BUCKETS,
        rope_extent: tuple[int, int] = (96, 96),
        vae_decoder_tile_sizes: tuple[tuple[int, int], ...] = VAE_TILE_SIZES,
        vae_encoder_tile_sizes: tuple[tuple[int, int], ...] = VAE_TILE_SIZES,
        output_layers: tuple[int, int, int] = (9, 18, 27),
        bits: int = 8,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError("weight precision must be 4 or 8 bits")
        selected = tuple(components)
        buckets = tuple(int(t) for t in token_buckets)
        dec_tiles = tuple((int(h), int(w)) for h, w in vae_decoder_tile_sizes)
        enc_tiles = tuple((int(h), int(w)) for h, w in vae_encoder_tile_sizes)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of Flux.2 components")
        if not buckets or len(set(buckets)) != len(buckets):
            raise ValueError("token_buckets must be nonempty and unique")
        if not dec_tiles or len(set(dec_tiles)) != len(dec_tiles):
            raise ValueError("vae_decoder_tile_sizes must be nonempty and unique")
        if not enc_tiles or len(set(enc_tiles)) != len(enc_tiles):
            raise ValueError("vae_encoder_tile_sizes must be nonempty and unique")
        self.components = selected
        self.context_length = int(context_length)
        self.token_buckets = buckets
        self.rope_extent = (int(rope_extent[0]), int(rope_extent[1]))
        self.vae_decoder_tile_sizes = dec_tiles
        self.vae_encoder_tile_sizes = enc_tiles
        self.output_layers = (int(output_layers[0]), int(output_layers[1]), int(output_layers[2]))
        self.bits = bits
        self.weight_options = quantization_options(int8=bits == 8) if weight_options is None else weight_options

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "context_length": self.context_length,
            "token_buckets": list(self.token_buckets),
            "rope_extent": list(self.rope_extent),
            "vae_decoder_tile_sizes": [list(size) for size in self.vae_decoder_tile_sizes],
            "vae_encoder_tile_sizes": [list(size) for size in self.vae_encoder_tile_sizes],
            "output_layers": list(self.output_layers),
            "bits": self.bits,
            "weight_options": self.weight_options,
        }

    def _build_text_encoder_spec(self) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        built = build_text_encoder(
            TextConfig.from_dict(config),
            context_length=self.context_length,
            output_layers=self.output_layers,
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
            **self.weight_options["transformer"],
        )
        return CraftGraphSpec(
            component="transformer",
            bucket=capacity,
            name=format_graph_name(self.model_name, "transformer", f"ctx{self.context_length}_dynamic_{capacity}"),
            weight_group="transformer",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("transformer"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vae_decoder_spec(self, tile_h: int, tile_w: int) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "vae" / "config.json").read_text(encoding="utf-8"))
        built = build_vae_decoder(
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

    def _build_vae_encoder_spec(self, tile_h: int, tile_w: int) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "vae" / "config.json").read_text(encoding="utf-8"))
        built = build_vae_encoder(
            VAEConfig.from_dict(config),
            tile_size=(tile_h, tile_w),
            **self.weight_options["vae_encoder"],
        )
        return CraftGraphSpec(
            component="vae_encoder",
            bucket=f"{tile_w}:{tile_h}",
            name=format_graph_name(self.model_name, "vae_encoder", f"{tile_w}x{tile_h}"),
            weight_group="vae_encoder",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("vae_encoder"),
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
                for capacity in self.token_buckets:
                    entries.append(
                        GraphEntry(
                            format_graph_name(
                                self.model_name, "transformer", f"ctx{self.context_length}_dynamic_{capacity}"
                            ),
                            lambda c=capacity: self._build_transformer_spec(c),
                        )
                    )
            elif component == "vae":
                for tile_h, tile_w in self.vae_decoder_tile_sizes:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}"),
                            lambda th=tile_h, tw=tile_w: self._build_vae_decoder_spec(th, tw),
                        )
                    )
            else:
                for tile_h, tile_w in self.vae_encoder_tile_sizes:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "vae_encoder", f"{tile_w}x{tile_h}"),
                            lambda th=tile_h, tw=tile_w: self._build_vae_encoder_spec(th, tw),
                        )
                    )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> FluxWeightResolver:
        return FluxWeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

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
        resolver: FluxWeightResolver,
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
    """Build and materialize Flux.2's CraftBundle; the pipeline owns publication."""
    pipeline = FluxCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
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
    common.add_argument("--token-buckets", type=int, nargs="+", default=TOKEN_BUCKETS)
    common.add_argument("--rope-extent", type=_size, default=(96, 96), metavar="HEIGHTxWIDTH")
    common.add_argument("--vae-decoder-tile-sizes", type=_size, nargs="+", default=VAE_TILE_SIZES)
    common.add_argument("--vae-encoder-tile-sizes", type=_size, nargs="+", default=VAE_TILE_SIZES)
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
    args["token_buckets"] = tuple(args["token_buckets"])
    args["vae_decoder_tile_sizes"] = tuple(args["vae_decoder_tile_sizes"])
    args["vae_encoder_tile_sizes"] = tuple(args["vae_encoder_tile_sizes"])
    args["weight_options"] = quantization_options(
        int8=args.pop("int8"),
        quant_groups=args.pop("quant_groups"),
    )
    pipeline = FluxCraftPipeline(**args)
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
