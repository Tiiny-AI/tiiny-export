"""FLUX 3 Image Klein native Craft pipeline built on CraftExportPipeline."""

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
from tiiny_export.exporters.image_gen.flux3_klein.craft.dynamic_text_encoder import build_dynamic_text_encoder
from tiiny_export.exporters.image_gen.flux3_klein.craft.dynamic_transformer import (
    build_dynamic_joint,
    build_dynamic_output,
    build_dynamic_stream,
)
from tiiny_export.exporters.image_gen.flux3_klein.craft.specs import (
    ALL_CRAFT_COMPONENTS,
    TRANSFORMER_COMPONENTS,
    quantization_options,
)
from tiiny_export.exporters.image_gen.flux3_klein.craft.text_encoder import TextConfig
from tiiny_export.exporters.image_gen.flux3_klein.craft.transformer import (
    TransformerConfig,
)
from tiiny_export.exporters.image_gen.flux3_klein.craft.vae import VAEConfig, build_vae_decoder, build_vae_encoder
from tiiny_export.exporters.image_gen.flux3_klein.craft.weights import Flux3WeightResolver
from tiiny_export.exporters.image_gen.flux3_klein.specs import (
    IMAGE_CAPACITY,
    JOINT_CAPACITY,
    REFERENCE_CAPACITY,
    RESIDUAL_SCALE,
    TEXT_CAPACITY,
)


COMPONENTS = ALL_CRAFT_COMPONENTS
IMAGE_STREAM_TOKENS = (IMAGE_CAPACITY,)
REFERENCE_STREAM_TOKENS = (REFERENCE_CAPACITY,)
TEXT_STREAM_TOKENS = (TEXT_CAPACITY,)
JOINT_TOKENS = (JOINT_CAPACITY,)
OUTPUT_TOKENS = (IMAGE_CAPACITY,)
VAE_TILE_SIZES = ((256, 256), (320, 320), (512, 512), (768, 768))


def build_options(component: str) -> tir.BuildOptions:
    if component not in COMPONENTS:
        raise ValueError(f"unknown FLUX 3 component: {component}")
    use_fa = component not in ("vae_decoder", "vae_encoder", "transformer_output")
    return tir.BuildOptions(
        ncore=2,
        opt_level=2,
        subgraph_level=0,
        intrinsic_mode=True,
        jobs=16,
        codegen_backend="cpp-v2",
        flash_attention=2 if use_fa else 0,
        llm_opt=False,
    )


class Flux3CraftPipeline(CraftExportPipeline):
    """Declare FLUX 3 text encoder, 5-stage split DiT, and VAE decoder/encoder Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "flux.3_image_klein",
        components: tuple[str, ...] = COMPONENTS,
        text_tokens: int = 1024,
        residual_scale: float = RESIDUAL_SCALE,
        image_stream_tokens: tuple[int, ...] = IMAGE_STREAM_TOKENS,
        reference_stream_tokens: tuple[int, ...] = REFERENCE_STREAM_TOKENS,
        text_stream_tokens: tuple[int, ...] = TEXT_STREAM_TOKENS,
        joint_tokens: tuple[int, ...] = JOINT_TOKENS,
        output_tokens: tuple[int, ...] = OUTPUT_TOKENS,
        vae_decoder_tile_sizes: tuple[tuple[int, int], ...] = VAE_TILE_SIZES,
        vae_encoder_tile_sizes: tuple[tuple[int, int], ...] = VAE_TILE_SIZES,
        bits: int = 4,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError("weight precision must be 4 or 8 bits")
        selected = tuple(components)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError(f"components must be a nonempty unique subset of {COMPONENTS}")
        self.components = selected
        self.text_tokens = int(text_tokens)
        self.residual_scale = float(residual_scale)
        self.image_stream_tokens = tuple(int(v) for v in image_stream_tokens)
        self.reference_stream_tokens = tuple(int(v) for v in reference_stream_tokens)
        self.text_stream_tokens = tuple(int(v) for v in text_stream_tokens)
        self.joint_tokens = tuple(int(v) for v in joint_tokens)
        self.output_tokens = tuple(int(v) for v in output_tokens)
        self.vae_decoder_tile_sizes = tuple((int(h), int(w)) for h, w in vae_decoder_tile_sizes)
        self.vae_encoder_tile_sizes = tuple((int(h), int(w)) for h, w in vae_encoder_tile_sizes)
        self.bits = bits
        self.weight_options = quantization_options(int8=bits == 8) if weight_options is None else weight_options

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "text_tokens": self.text_tokens,
            "residual_scale": self.residual_scale,
            "image_stream_tokens": list(self.image_stream_tokens),
            "reference_stream_tokens": list(self.reference_stream_tokens),
            "text_stream_tokens": list(self.text_stream_tokens),
            "joint_tokens": list(self.joint_tokens),
            "output_tokens": list(self.output_tokens),
            "vae_decoder_tile_sizes": [list(size) for size in self.vae_decoder_tile_sizes],
            "vae_encoder_tile_sizes": [list(size) for size in self.vae_encoder_tile_sizes],
            "bits": self.bits,
            "weight_options": self.weight_options,
        }

    def _load_root_config(self) -> dict:
        root_cfg = self.model_dir / "config.json"
        if root_cfg.is_file():
            return json.loads(root_cfg.read_text(encoding="utf-8"))
        return {}

    def _load_transformer_config(self) -> TransformerConfig:
        root = self._load_root_config()
        if "dit" in root:
            return TransformerConfig.from_dict(root)
        tr_cfg = self.model_dir / "transformer" / "config.json"
        if tr_cfg.is_file():
            return TransformerConfig.from_dict(json.loads(tr_cfg.read_text(encoding="utf-8")))
        return TransformerConfig()

    def _load_vae_config(self) -> VAEConfig:
        vae_cfg = self.model_dir / "vae" / "config.json"
        if vae_cfg.is_file():
            return VAEConfig.from_dict(json.loads(vae_cfg.read_text(encoding="utf-8")))
        return VAEConfig()

    def _build_text_encoder_spec(self) -> CraftGraphSpec:
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        built = build_dynamic_text_encoder(
            TextConfig.from_dict(raw),
            sequence_length=self.text_tokens,
            residual_scale=self.residual_scale,
            **self.weight_options["text_encoder"],
        )
        return CraftGraphSpec(
            component="text_encoder",
            bucket="__default__",
            name=format_graph_name(self.model_name, "text_encoder", f"s{self.text_tokens}"),
            weight_group="text_encoder",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("text_encoder"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_stream_spec(self, component: str, tokens: int) -> CraftGraphSpec:
        mode = {
            "transformer_image_stream": "image",
            "transformer_reference_stream": "reference",
            "transformer_text_stream": "text",
        }[component]
        built = build_dynamic_stream(
            self._load_transformer_config(),
            mode=mode,
            tokens=tokens,
            residual_scale=self.residual_scale,
            **self.weight_options[component],
        )
        return CraftGraphSpec(
            component=component,
            bucket=tokens,
            name=format_graph_name(self.model_name, component, f"t{tokens}"),
            weight_group="transformer",
            program=built.program,
            registry=built.registry,
            compile_options=build_options(component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_joint_spec(self, tokens: int) -> CraftGraphSpec:
        built = build_dynamic_joint(
            self._load_transformer_config(),
            tokens=tokens,
            residual_scale=self.residual_scale,
            **self.weight_options["transformer_joint"],
        )
        return CraftGraphSpec(
            component="transformer_joint",
            bucket=tokens,
            name=format_graph_name(self.model_name, "transformer_joint", f"t{tokens}"),
            weight_group="transformer",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("transformer_joint"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_output_spec(self, tokens: int) -> CraftGraphSpec:
        built = build_dynamic_output(
            self._load_transformer_config(),
            tokens=tokens,
            residual_scale=self.residual_scale,
            **self.weight_options["transformer_output"],
        )
        return CraftGraphSpec(
            component="transformer_output",
            bucket=tokens,
            name=format_graph_name(self.model_name, "transformer_output", f"t{tokens}"),
            weight_group="transformer",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("transformer_output"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vae_decoder_spec(self, tile_h: int, tile_w: int) -> CraftGraphSpec:
        built = build_vae_decoder(
            self._load_vae_config(),
            tile_size=(tile_h, tile_w),
            **self.weight_options["vae_decoder"],
        )
        return CraftGraphSpec(
            component="vae_decoder",
            bucket=f"{tile_w}:{tile_h}",
            name=format_graph_name(self.model_name, "vae_decoder", f"{tile_w}x{tile_h}"),
            weight_group="vae_decoder",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("vae_decoder"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vae_encoder_spec(self, tile_h: int, tile_w: int) -> CraftGraphSpec:
        built = build_vae_encoder(
            self._load_vae_config(),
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
        stream_buckets = {
            "transformer_image_stream": self.image_stream_tokens,
            "transformer_reference_stream": self.reference_stream_tokens,
            "transformer_text_stream": self.text_stream_tokens,
        }
        for component in self.components:
            if component == "text_encoder":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "text_encoder", f"s{self.text_tokens}"),
                        self._build_text_encoder_spec,
                    )
                )
            elif component in stream_buckets:
                for tokens in stream_buckets[component]:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, component, f"t{tokens}"),
                            lambda comp=component, tok=tokens: self._build_stream_spec(comp, tok),
                        )
                    )
            elif component == "transformer_joint":
                for tokens in self.joint_tokens:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "transformer_joint", f"t{tokens}"),
                            lambda tok=tokens: self._build_joint_spec(tok),
                        )
                    )
            elif component == "transformer_output":
                for tokens in self.output_tokens:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "transformer_output", f"t{tokens}"),
                            lambda tok=tokens: self._build_output_spec(tok),
                        )
                    )
            elif component == "vae_decoder":
                for tile_h, tile_w in self.vae_decoder_tile_sizes:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "vae_decoder", f"{tile_w}x{tile_h}"),
                            lambda h=tile_h, w=tile_w: self._build_vae_decoder_spec(h, w),
                        )
                    )
            elif component == "vae_encoder":
                for tile_h, tile_w in self.vae_encoder_tile_sizes:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "vae_encoder", f"{tile_w}x{tile_h}"),
                            lambda h=tile_h, w=tile_w: self._build_vae_encoder_spec(h, w),
                        )
                    )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> Flux3WeightResolver:
        return Flux3WeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw.get("text_config", raw)
        return {
            "token_embedding.safetensors": LookupAsset(
                source="model.language_model.embed_tokens.weight",
                shape=(int(text_cfg["vocab_size"]), int(text_cfg["hidden_size"])),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: Flux3WeightResolver,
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
    """Build and materialize FLUX 3 Image Klein's CraftBundle; the pipeline owns publication."""
    pipeline = Flux3CraftPipeline(model_dir=model_dir, model_name=model_name, **options)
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
    common.add_argument("--text-tokens", type=int, default=1024)
    common.add_argument("--image-stream-tokens", type=int, nargs="+", default=IMAGE_STREAM_TOKENS)
    common.add_argument("--reference-stream-tokens", type=int, nargs="+", default=REFERENCE_STREAM_TOKENS)
    common.add_argument("--text-stream-tokens", type=int, nargs="+", default=TEXT_STREAM_TOKENS)
    common.add_argument("--joint-tokens", type=int, nargs="+", default=JOINT_TOKENS)
    common.add_argument("--output-tokens", type=int, nargs="+", default=OUTPUT_TOKENS)
    common.add_argument("--vae-decoder-tile-sizes", type=_size, nargs="+", default=VAE_TILE_SIZES)
    common.add_argument("--vae-encoder-tile-sizes", type=_size, nargs="+", default=VAE_TILE_SIZES)
    common.add_argument("--int8", action="store_true")
    common.add_argument("--quant-groups", type=parse_quant_groups)
    common.add_argument("--emit-ir", choices=("auto", "always", "never"), default="auto")
    common.add_argument("--max-concurrent", type=int, default=1)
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
    for key in (
        "image_stream_tokens",
        "reference_stream_tokens",
        "text_stream_tokens",
        "joint_tokens",
        "output_tokens",
        "vae_decoder_tile_sizes",
        "vae_encoder_tile_sizes",
    ):
        args[key] = tuple(args[key])
    int8 = args.pop("int8")
    args["weight_options"] = quantization_options(int8=int8, quant_groups=args.pop("quant_groups"))
    args["bits"] = 8 if int8 else 4
    pipeline = Flux3CraftPipeline(**args)
    with run_context(output_dir, {"action": action, "cache_dir": cache_dir, **args}, max_concurrent=limit):
        if action == "mlir":
            pipeline.export_mlir(output_dir)
            return
        _, compiled, _ = pipeline.compile(
            cache_dir=cache_dir,
            debug_dir=output_dir / "ir",
            max_concurrent=limit,
            emit_ir=emit_ir,
        )
        write_json(output_dir / "compile.json", {"graphs": [{"name": g.name, "report": g.report} for g in compiled]})


__all__ = [
    "COMPONENTS",
    "TRANSFORMER_COMPONENTS",
    "Flux3CraftPipeline",
    "build_options",
    "export_craft_bundle",
    "main",
]


if __name__ == "__main__":
    main()
