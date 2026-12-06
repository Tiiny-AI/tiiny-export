"""MOSS Image native Craft pipeline built on CraftExportPipeline."""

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
from tiiny_export.exporters.image_gen.moss_image.craft.dynamic_transformer import build_dynamic_transformer
from tiiny_export.exporters.image_gen.moss_image.craft.specs import quantization_options
from tiiny_export.exporters.image_gen.moss_image.craft.text_encoder import (
    TextConfig,
    TextProjectionConfig,
    build_text_encoder,
)
from tiiny_export.exporters.image_gen.moss_image.craft.transformer import (
    UNCOND_SKIP_LAYER,
    TransformerConfig,
)
from tiiny_export.exporters.image_gen.moss_image.craft.vae import VAEConfig, build_vae
from tiiny_export.exporters.image_gen.moss_image.craft.weights import MOSSImageWeightResolver


COMPONENTS = ("text_encoder", "transformer", "transformer_uncond", "vae")
JOINT_LENGTHS = (8192,)
VAE_TILE_SIZES = ((256, 256), (512, 512))


def build_options(component: str, *, bits: int = 8) -> tir.BuildOptions:
    if component not in COMPONENTS:
        raise ValueError(f"unknown component: {component}")
    ncore = 1 if component == "vae" and bits == 4 else 2
    return tir.BuildOptions(
        ncore=ncore,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=16,
        codegen_backend="cpp-v2",
        flash_attention=0 if component == "vae" else 2,
        llm_opt=False,
    )


class MOSSImageCraftPipeline(CraftExportPipeline):
    """Declare MOSS Image text_encoder, transformer, transformer_uncond, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "moss_image_base",
        components: tuple[str, ...] = COMPONENTS,
        text_length: int = 1024,
        max_text_length: int = 1024,
        joint_lengths: tuple[int, ...] = JOINT_LENGTHS,
        rope_extent: tuple[int, int] = (96, 96),
        vae_tile_sizes: tuple[tuple[int, int], ...] = VAE_TILE_SIZES,
        bits: int = 8,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError("weight precision must be 4 or 8 bits")
        selected = tuple(components)
        lengths = tuple(int(v) for v in joint_lengths)
        tiles = tuple((int(h), int(w)) for h, w in vae_tile_sizes)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of MOSS Image components")
        if not lengths or len(set(lengths)) != len(lengths):
            raise ValueError("joint_lengths must be nonempty and unique")
        if not tiles or len(set(tiles)) != len(tiles):
            raise ValueError("vae_tile_sizes must be nonempty and unique")
        self.components = selected
        self.text_length = int(text_length)
        self.max_text_length = int(max_text_length)
        self.joint_lengths = lengths
        self.rope_extent = (int(rope_extent[0]), int(rope_extent[1]))
        self.vae_tile_sizes = tiles
        self.bits = bits
        self.weight_options = quantization_options(int8=bits == 8) if weight_options is None else weight_options

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "text_length": self.text_length,
            "max_text_length": self.max_text_length,
            "joint_lengths": list(self.joint_lengths),
            "rope_extent": list(self.rope_extent),
            "vae_tile_sizes": [list(size) for size in self.vae_tile_sizes],
            "bits": self.bits,
            "weight_options": self.weight_options,
        }

    def _build_text_encoder_spec(self) -> CraftGraphSpec:
        text_json = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        tr_json = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        opts = self.weight_options["text_encoder"]
        built = build_text_encoder(
            TextConfig.from_dict(text_json),
            TextProjectionConfig.from_dict(tr_json),
            text_length=self.text_length,
            **opts,
        )
        return CraftGraphSpec(
            component="text_encoder",
            bucket=str(self.text_length),
            name=format_graph_name(self.model_name, "text_encoder", f"{self.text_length}"),
            weight_group="text_encoder",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("text_encoder", bits=opts["bits"]),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_transformer_spec(self, joint_length: int, *, uncond: bool = False) -> CraftGraphSpec:
        tr_json = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        opts = self.weight_options["transformer"]
        skip_layer = UNCOND_SKIP_LAYER if uncond else None
        component = "transformer_uncond" if uncond else "transformer"
        suffix = f"joint_{joint_length}_skip{UNCOND_SKIP_LAYER}" if uncond else f"joint_{joint_length}"
        built = build_dynamic_transformer(
            TransformerConfig.from_dict(tr_json),
            joint_length=joint_length,
            max_text_length=self.max_text_length,
            rope_extent=self.rope_extent,
            skip_layer=skip_layer,
            **opts,
        )
        return CraftGraphSpec(
            component=component,
            bucket=str(joint_length),
            name=format_graph_name(self.model_name, component, suffix),
            weight_group="transformer",
            program=built.program,
            registry=built.registry,
            compile_options=build_options(component, bits=opts["bits"]),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vae_spec(self, tile_h: int, tile_w: int) -> CraftGraphSpec:
        vae_json = json.loads((self.model_dir / "vae" / "config.json").read_text(encoding="utf-8"))
        opts = self.weight_options["vae"]
        built = build_vae(VAEConfig.from_dict(vae_json), tile_size=(tile_h, tile_w), **opts)
        return CraftGraphSpec(
            component="vae",
            bucket=f"{tile_w}:{tile_h}",
            name=format_graph_name(self.model_name, "vae", f"{tile_w}x{tile_h}"),
            weight_group="vae",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("vae", bits=opts["bits"]),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "text_encoder":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "text_encoder", f"{self.text_length}"),
                        self._build_text_encoder_spec,
                    )
                )
            elif component == "transformer":
                for length in self.joint_lengths:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "transformer", f"joint_{length}"),
                            lambda seq=length: self._build_transformer_spec(seq, uncond=False),
                        )
                    )
            elif component == "transformer_uncond":
                for length in self.joint_lengths:
                    entries.append(
                        GraphEntry(
                            format_graph_name(
                                self.model_name, "transformer_uncond", f"joint_{length}_skip{UNCOND_SKIP_LAYER}"
                            ),
                            lambda seq=length: self._build_transformer_spec(seq, uncond=True),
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
    ) -> MOSSImageWeightResolver:
        return MOSSImageWeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw.get("text_config", raw)
        return {
            "token_embedding.safetensors": LookupAsset(
                source="language_model.embed_tokens.weight",
                shape=(int(text_cfg["vocab_size"]), int(text_cfg["hidden_size"])),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: MOSSImageWeightResolver,
        bundle_root: Path,
    ) -> dict[str, dict[str, str]]:
        if weight_group != "text_encoder":
            return {}
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw.get("text_config", raw)
        assets = materialize_lookup_assets(resolver, self.lookup_assets(), bundle_root)
        text_config_path = Path(bundle_root) / "text_config.json"
        text_config_path.write_text(json.dumps(text_cfg, indent=2) + "\n", encoding="utf-8")
        assets["text_config.json"] = "text_config.json"
        return {"text_encoder": assets}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options,
):
    """Build and materialize MOSS Image's CraftBundle; the pipeline owns publication."""
    pipeline = MOSSImageCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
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
    common.add_argument("--text-length", type=int, default=1024)
    common.add_argument("--max-text-length", type=int, default=1024)
    common.add_argument("--joint-lengths", type=int, nargs="+", default=JOINT_LENGTHS)
    common.add_argument("--rope-extent", type=_size, default=(96, 96), metavar="HEIGHTxWIDTH")
    common.add_argument("--vae-tile-sizes", type=_size, nargs="+", default=VAE_TILE_SIZES, metavar="HEIGHTxWIDTH")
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
    args["joint_lengths"] = tuple(args["joint_lengths"])
    args["vae_tile_sizes"] = tuple(args["vae_tile_sizes"])
    args["weight_options"] = quantization_options(
        int8=args.pop("int8"),
        quant_groups=args.pop("quant_groups"),
    )
    pipeline = MOSSImageCraftPipeline(**args)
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
