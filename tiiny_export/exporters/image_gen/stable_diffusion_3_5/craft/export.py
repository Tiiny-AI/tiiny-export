"""Export and compile SD3.5 Craft graphs (CLIP-L, CLIP-G, T5-XXL, MMDiT, VAE)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import tiiny_ir as tir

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
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.clip import CLIPConfig, build_clip
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.dynamic_transformer import build_dynamic_transformer
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.specs import quantization_options
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.t5 import T5Config, build_t5
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.transformer import TransformerConfig
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.vae import VAEConfig, build_vae
from tiiny_export.exporters.image_gen.stable_diffusion_3_5.craft.weights import SD35WeightResolver


COMPONENTS = ("clip_l", "clip_g", "t5", "transformer", "vae")
IMAGE_TOKEN_CAPACITIES = (6144,)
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
        flash_attention=0 if component == "vae" else 2,
        llm_opt=False,
    )


class SD35CraftPipeline(CraftExportPipeline):
    """Declare SD3.5 clip_l, clip_g, t5, transformer, and vae Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "stable_diffusion_3_5_large_turbo",
        components: tuple[str, ...] = COMPONENTS,
        clip_sequence_length: int = 77,
        t5_sequence_length: int = 256,
        image_token_capacities: tuple[int, ...] = IMAGE_TOKEN_CAPACITIES,
        vae_tile_sizes: tuple[tuple[int, int], ...] = VAE_TILE_SIZES,
        bits: int = 8,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError("weight precision must be 4 or 8 bits")
        selected = tuple(components)
        caps = tuple(int(c) for c in image_token_capacities)
        tiles = tuple((int(h), int(w)) for h, w in vae_tile_sizes)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of SD3.5 components")
        if not caps or len(set(caps)) != len(caps) or any(c <= 0 or c % 64 for c in caps):
            raise ValueError("image_token_capacities must be nonempty, unique positive multiples of 64")
        if not tiles or len(set(tiles)) != len(tiles):
            raise ValueError("vae_tile_sizes must be nonempty and unique")
        self.components = selected
        self.clip_sequence_length = int(clip_sequence_length)
        self.t5_sequence_length = int(t5_sequence_length)
        self.image_token_capacities = caps
        self.vae_tile_sizes = tiles
        self.bits = bits
        self.weight_options = quantization_options(int8=bits == 8) if weight_options is None else weight_options

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "clip_sequence_length": self.clip_sequence_length,
            "t5_sequence_length": self.t5_sequence_length,
            "image_token_capacities": list(self.image_token_capacities),
            "vae_tile_sizes": [list(size) for size in self.vae_tile_sizes],
            "bits": self.bits,
            "weight_options": self.weight_options,
        }

    def _build_clip_spec(self, component: str) -> CraftGraphSpec:
        subfolder = "text_encoder" if component == "clip_l" else "text_encoder_2"
        config = json.loads((self.model_dir / subfolder / "config.json").read_text(encoding="utf-8"))
        built = build_clip(
            CLIPConfig.from_dict(config),
            component=component,
            sequence_length=self.clip_sequence_length,
            **self.weight_options[component],
        )
        return CraftGraphSpec(
            component=component,
            bucket="__default__",
            name=format_graph_name(self.model_name, built.name),
            weight_group=component,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_t5_spec(self) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "text_encoder_3" / "config.json").read_text(encoding="utf-8"))
        built = build_t5(
            T5Config.from_dict(config),
            sequence_length=self.t5_sequence_length,
            **self.weight_options["t5"],
        )
        return CraftGraphSpec(
            component="t5",
            bucket="__default__",
            name=format_graph_name(self.model_name, built.name),
            weight_group="t5",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("t5"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_transformer_spec(self, image_token_capacity: int) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
        text_len = self.clip_sequence_length + self.t5_sequence_length
        built = build_dynamic_transformer(
            TransformerConfig.from_dict(config),
            image_token_capacity=image_token_capacity,
            text_sequence_length=text_len,
            **self.weight_options["transformer"],
        )
        return CraftGraphSpec(
            component="transformer",
            bucket=f"dynamic_{image_token_capacity}",
            name=format_graph_name(self.model_name, built.name),
            weight_group="transformer",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("transformer"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vae_spec(self, height: int, width: int) -> CraftGraphSpec:
        config = json.loads((self.model_dir / "vae" / "config.json").read_text(encoding="utf-8"))
        built = build_vae(
            VAEConfig.from_dict(config),
            tile_size=(height, width),
            **self.weight_options["vae"],
        )
        return CraftGraphSpec(
            component="vae",
            bucket=f"{width}:{height}",
            name=format_graph_name(self.model_name, built.name),
            weight_group="vae",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("vae"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        text_len = self.clip_sequence_length + self.t5_sequence_length
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "clip_l":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"clip_l_seq{self.clip_sequence_length}"),
                        lambda: self._build_clip_spec("clip_l"),
                    )
                )
            elif component == "clip_g":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"clip_g_seq{self.clip_sequence_length}"),
                        lambda: self._build_clip_spec("clip_g"),
                    )
                )
            elif component == "t5":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"t5_seq{self.t5_sequence_length}"),
                        self._build_t5_spec,
                    )
                )
            elif component == "transformer":
                for capacity in self.image_token_capacities:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, f"transformer_dynamic_{capacity}_text{text_len}"),
                            lambda c=capacity: self._build_transformer_spec(c),
                        )
                    )
            elif component == "vae":
                for height, width in self.vae_tile_sizes:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, f"vae_{width}x{height}"),
                            lambda h=height, w=width: self._build_vae_spec(h, w),
                        )
                    )
        return entries

    def create_resolver(self, weight_group: str, registry, params_cache_dir: Path):
        return SD35WeightResolver(self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        assets: dict[str, LookupAsset] = {}
        if "clip_l" in self.components:
            cfg = CLIPConfig.from_dict(
                json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
            )
            assets["clip_l_token_embedding.safetensors"] = LookupAsset(
                "text_model.embeddings.token_embedding.weight", (cfg.vocab_size, cfg.hidden_size)
            )
        if "clip_g" in self.components:
            cfg = CLIPConfig.from_dict(
                json.loads((self.model_dir / "text_encoder_2" / "config.json").read_text(encoding="utf-8"))
            )
            assets["clip_g_token_embedding.safetensors"] = LookupAsset(
                "text_model.embeddings.token_embedding.weight", (cfg.vocab_size, cfg.hidden_size)
            )
        if "t5" in self.components:
            cfg = T5Config.from_dict(
                json.loads((self.model_dir / "text_encoder_3" / "config.json").read_text(encoding="utf-8"))
            )
            assets["t5_token_embedding.safetensors"] = LookupAsset("shared.weight", (cfg.vocab_size, cfg.d_model))
        if "transformer" in self.components:
            cfg = TransformerConfig.from_dict(
                json.loads((self.model_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
            )
            assets["transformer_position_embedding.safetensors"] = LookupAsset(
                "pos_embed.pos_embed", (1, cfg.pos_embed_max_size * cfg.pos_embed_max_size, cfg.hidden_size)
            )
        return assets

    def materialize_assets(self, weight_group: str, resolver, bundle_root: Path) -> dict[str, dict[str, str]]:
        asset_map = {
            "clip_l": "clip_l_token_embedding.safetensors",
            "clip_g": "clip_g_token_embedding.safetensors",
            "t5": "t5_token_embedding.safetensors",
            "transformer": "transformer_position_embedding.safetensors",
        }
        target_name = asset_map.get(weight_group)
        if target_name is None:
            return {}
        decl = self.lookup_assets().get(target_name)
        if decl is None:
            return {}
        return {weight_group: materialize_lookup_assets(resolver, {target_name: decl}, bundle_root)}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options,
):
    """Build and materialize SD3.5's CraftBundle; the pipeline owns publication."""
    pipeline = SD35CraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def _size(value: str) -> tuple[int, int]:
    try:
        first, second = (int(part) for part in value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT") from error
    return first, second


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Inspect or compile SD3.5 Craft graphs; use tiiny-export for runtime packages"
    )
    commands = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-dir", required=True)
    common.add_argument("--output-dir", required=True)
    common.add_argument("--model-name", default="stable_diffusion_3_5_large_turbo")
    common.add_argument("--components", nargs="+", choices=COMPONENTS, default=list(COMPONENTS))
    common.add_argument("--clip-sequence-length", type=int, default=77)
    common.add_argument("--t5-sequence-length", type=int, default=256)
    common.add_argument(
        "--image-token-capacities",
        nargs="+",
        type=int,
        default=list(IMAGE_TOKEN_CAPACITIES),
        metavar="TOKENS",
    )
    common.add_argument("--vae-tile-sizes", nargs="+", type=_size, default=list(VAE_TILE_SIZES), metavar="HEIGHTxWIDTH")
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
    pipeline = SD35CraftPipeline(
        **args,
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
