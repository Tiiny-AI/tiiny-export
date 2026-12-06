"""MiniMax H3 Image native Craft pipeline built on CraftExportPipeline."""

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
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.dit import DiTConfig, build_image_projection
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.dynamic_denoiser import build_dynamic_denoiser
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.dynamic_text_encoder import build_dynamic_text_encoder
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.dynamic_vision_encoder import build_dynamic_vision_encoder
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.specs import ALL_CRAFT_COMPONENTS
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.text_encoder import TextConfig
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.vae import VAEConfig, build_vae_decode, build_vae_encode
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.vision_encoder import VisionConfig
from tiiny_export.exporters.image_gen.minimax_h3_image.craft.weights import MiniMaxH3ImageWeightResolver
from tiiny_export.exporters.image_gen.minimax_h3_image.specs import (
    DIT_COMPONENTS,
    MODEL_TYPE,
    MODELS,
    NATIVE_CAPACITY,
    TEXT_CHUNK_TOKENS,
    TEXT_COMPONENTS,
    dit_layer_ranges,
    quantization_options,
    text_layer_ranges,
)


COMPONENTS = ALL_CRAFT_COMPONENTS
_DEFAULT_CFG = MODELS[MODEL_TYPE]
DEFAULT_VISION_PATCH_TOKENS = NATIVE_CAPACITY.vision_patches
DEFAULT_TEXT_TOKEN_LENGTHS = NATIVE_CAPACITY.text
DEFAULT_IMAGE_TOKEN_CAPACITIES = (NATIVE_CAPACITY.projection_tile,)
DEFAULT_DIT_TOKEN_LENGTHS = NATIVE_CAPACITY.dit
DEFAULT_VAE_TILE_SIZE = _DEFAULT_CFG.vae_tile_size


def build_options(component: str) -> tir.BuildOptions:
    if component not in COMPONENTS:
        raise ValueError(f"unknown MiniMax H3 Image component: {component}")
    use_fa = component not in ("image_projection", "vae_encode", *DIT_COMPONENTS)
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


class MiniMaxH3ImageCraftPipeline(CraftExportPipeline):
    """Declare MiniMax H3 Image vision, text, projection, denoiser, and VAE Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "minimax_h3_image",
        components: tuple[str, ...] = COMPONENTS,
        vision_patch_tokens: int = DEFAULT_VISION_PATCH_TOKENS,
        text_token_lengths: tuple[int, ...] = DEFAULT_TEXT_TOKEN_LENGTHS,
        image_token_capacities: tuple[int, ...] = DEFAULT_IMAGE_TOKEN_CAPACITIES,
        dit_token_lengths: tuple[int, ...] = DEFAULT_DIT_TOKEN_LENGTHS,
        vae_tile_size: int = DEFAULT_VAE_TILE_SIZE,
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
        self.vision_patch_tokens = int(vision_patch_tokens)
        self.text_token_lengths = tuple(int(v) for v in text_token_lengths)
        self.image_token_capacities = tuple(int(v) for v in image_token_capacities)
        self.dit_token_lengths = tuple(int(v) for v in dit_token_lengths)
        self.vae_tile_size = int(vae_tile_size)
        self.bits = bits
        self.weight_options = quantization_options(int8=bits == 8) if weight_options is None else weight_options

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "vision_patch_tokens": self.vision_patch_tokens,
            "text_token_lengths": list(self.text_token_lengths),
            "image_token_capacities": list(self.image_token_capacities),
            "dit_token_lengths": list(self.dit_token_lengths),
            "vae_tile_size": self.vae_tile_size,
            "bits": self.bits,
            "weight_options": self.weight_options,
        }

    def _load_json(self, relpath: str) -> dict:
        path = self.model_dir / relpath
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def _load_vision_config(self) -> VisionConfig:
        raw = self._load_json("text_encoder/config.json")
        return VisionConfig.from_dict(raw) if raw else VisionConfig()

    def _load_text_config(self) -> TextConfig:
        te_raw = self._load_json("text_encoder/config.json")
        tr_raw = self._load_json("transformer/config.json")
        return TextConfig.from_dicts(te_raw, tr_raw) if (te_raw or tr_raw) else TextConfig()

    def _load_dit_config(self) -> DiTConfig:
        raw = self._load_json("transformer/config.json")
        return DiTConfig.from_dict(raw) if raw else DiTConfig()

    def _load_vae_config(self) -> VAEConfig:
        raw = self._load_json("vae/config.json")
        return VAEConfig.from_dict(raw) if raw else VAEConfig()

    def _build_vision_encoder_spec(self) -> CraftGraphSpec:
        built = build_dynamic_vision_encoder(
            self._load_vision_config(),
            patch_sequence_length=self.vision_patch_tokens,
            window=1024,
            kv_precision="hmfp8",
            **self.weight_options["vision_encoder"],
        )
        return CraftGraphSpec(
            component="vision_encoder",
            bucket="__default__",
            name=format_graph_name(self.model_name, "vision_encoder", f"p{self.vision_patch_tokens}"),
            weight_group="vision_encoder",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("vision_encoder"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_text_encoder_spec(self, seq_len: int, component: str = "text_encoder") -> CraftGraphSpec:
        config = self._load_text_config()
        index = TEXT_COMPONENTS.index(component)
        built = build_dynamic_text_encoder(
            config,
            sequence_length=seq_len,
            window=TEXT_CHUNK_TOKENS,
            layer_range=text_layer_ranges(config.num_export_layers)[index],
            component=component,
            **self.weight_options["text_encoder"],
        )
        return CraftGraphSpec(
            component=component,
            bucket=str(seq_len),
            name=format_graph_name(self.model_name, component, f"t{seq_len}"),
            weight_group=component,
            program=built.program,
            registry=built.registry,
            compile_options=build_options("text_encoder"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_image_projection_spec(self, capacity: int) -> CraftGraphSpec:
        built = build_image_projection(
            self._load_dit_config(),
            image_token_capacity=capacity,
            **self.weight_options["image_projection"],
        )
        return CraftGraphSpec(
            component="image_projection",
            bucket=str(capacity),
            name=format_graph_name(self.model_name, "image_projection", f"i{capacity}"),
            weight_group="image_projection",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("image_projection"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_denoiser_spec(self, tokens: int, component: str = "denoiser") -> CraftGraphSpec:
        config = self._load_dit_config()
        index = DIT_COMPONENTS.index(component)
        built = build_dynamic_denoiser(
            config,
            packed_length=tokens,
            layer_range=dit_layer_ranges(config.num_layers)[index],
            component=component,
            **self.weight_options["denoiser"],
        )
        return CraftGraphSpec(
            component=component,
            bucket=str(tokens),
            name=format_graph_name(self.model_name, component, f"tok{tokens}"),
            weight_group=component,
            program=built.program,
            registry=built.registry,
            compile_options=build_options("denoiser"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vae_encode_spec(self) -> CraftGraphSpec:
        built = build_vae_encode(
            self._load_vae_config(),
            tile_size=self.vae_tile_size,
            **self.weight_options["vae_encode"],
        )
        return CraftGraphSpec(
            component="vae_encode",
            bucket="__default__",
            name=format_graph_name(self.model_name, "vae_encode", f"tile{self.vae_tile_size}"),
            weight_group="vae_encode",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("vae_encode"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vae_decode_spec(self) -> CraftGraphSpec:
        built = build_vae_decode(
            self._load_vae_config(),
            tile_size=self.vae_tile_size,
            **self.weight_options["vae_decode"],
        )
        return CraftGraphSpec(
            component="vae_decode",
            bucket="__default__",
            name=format_graph_name(self.model_name, "vae_decode", f"tile{self.vae_tile_size}"),
            weight_group="vae_decode",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("vae_decode"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "vision_encoder":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "vision_encoder", f"p{self.vision_patch_tokens}"),
                        self._build_vision_encoder_spec,
                    )
                )
            elif component in TEXT_COMPONENTS:
                for seq_len in self.text_token_lengths:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, component, f"t{seq_len}"),
                            lambda s=seq_len, c=component: self._build_text_encoder_spec(s, c),
                        )
                    )
            elif component == "image_projection":
                for cap in self.image_token_capacities:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, "image_projection", f"i{cap}"),
                            lambda c=cap: self._build_image_projection_spec(c),
                        )
                    )
            elif component in DIT_COMPONENTS:
                for tokens in self.dit_token_lengths:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, component, f"tok{tokens}"),
                            lambda t=tokens, c=component: self._build_denoiser_spec(t, c),
                        )
                    )
            elif component == "vae_encode":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "vae_encode", f"tile{self.vae_tile_size}"),
                        self._build_vae_encode_spec,
                    )
                )
            elif component == "vae_decode":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "vae_decode", f"tile{self.vae_tile_size}"),
                        self._build_vae_decode_spec,
                    )
                )
        return entries

    def cache_namespace(self, weight_group: str) -> str:
        # Independent deployment packages can reuse the same representative compile samples.
        if weight_group in TEXT_COMPONENTS:
            return "text_encoder"
        return "denoiser" if weight_group in DIT_COMPONENTS else weight_group

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> MiniMaxH3ImageWeightResolver:
        return MiniMaxH3ImageWeightResolver(
            self.model_dir, registry, component=weight_group, cache_dir=params_cache_dir
        )

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        raw = self._load_json("text_encoder/config.json")
        text_cfg = raw.get("text_config", raw)
        return {
            "token_embedding.safetensors": LookupAsset(
                source="model.language_model.embed_tokens.weight",
                shape=(int(text_cfg.get("vocab_size", 151936)), int(text_cfg.get("hidden_size", 5120))),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: MiniMaxH3ImageWeightResolver,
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
    """Build and materialize MiniMax H3 Image's CraftBundle; the pipeline owns publication."""
    pipeline = MiniMaxH3ImageCraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-dir", required=True)
    common.add_argument("--output-dir", required=True)
    common.add_argument("--model-name")
    common.add_argument("--components", nargs="+", choices=COMPONENTS, default=COMPONENTS)
    common.add_argument("--vision-patch-tokens", type=int, default=DEFAULT_VISION_PATCH_TOKENS)
    common.add_argument("--text-token-lengths", type=int, nargs="+", default=DEFAULT_TEXT_TOKEN_LENGTHS)
    common.add_argument("--image-token-capacities", type=int, nargs="+", default=DEFAULT_IMAGE_TOKEN_CAPACITIES)
    common.add_argument("--dit-token-lengths", type=int, nargs="+", default=DEFAULT_DIT_TOKEN_LENGTHS)
    common.add_argument("--vae-tile-size", type=int, default=DEFAULT_VAE_TILE_SIZE)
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
    for key in ("text_token_lengths", "image_token_capacities", "dit_token_lengths"):
        args[key] = tuple(args[key])
    int8 = args.pop("int8")
    args["weight_options"] = quantization_options(int8=int8, quant_groups=args.pop("quant_groups"))
    args["bits"] = 8 if int8 else 4
    pipeline = MiniMaxH3ImageCraftPipeline(**args)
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
    "MiniMaxH3ImageCraftPipeline",
    "build_options",
    "export_craft_bundle",
    "main",
]


if __name__ == "__main__":
    main()
