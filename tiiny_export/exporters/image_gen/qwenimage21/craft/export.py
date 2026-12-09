"""Qwen-Image 2.1 native Craft pipeline built on CraftExportPipeline."""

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
from tiiny_export.exporters.image_gen.qwenimage21.specs import (
    DIT_PREFIX_CAPACITY,
    MODELS,
    dynamic_target_capacity,
)

from .graph import (
    build_dynamic_target,
    build_prefix_image,
    build_prefix_text,
    build_text_encoder,
    build_vae_decoder,
    build_vae_encoder,
    build_vision,
    validate_cache_layouts,
)
from .specs import quantization_options
from .text_encoder import TextConfig
from .transformer import TransformerConfig
from .vae import VAEConfig
from .vision import VisionConfig
from .weights import QwenImageWeightResolver


COMPONENTS = (
    "text_encoder",
    "vision",
    "transformer_prefix_text",
    "transformer_prefix_image",
    "transformer_target_image",
    "vae_decoder",
    "vae_encoder",
)
_MODEL_CONFIG = MODELS["qwen_image_2.1"]
_PREFIX_IMAGE_TOKENS = max(h * w for h, w in _MODEL_CONFIG.vision_grids)
_TARGET_CAPACITY = dynamic_target_capacity(_MODEL_CONFIG)
_VAE_TILE = (_MODEL_CONFIG.vae_tile_size, _MODEL_CONFIG.vae_tile_size)
_WEIGHT_GROUP_CHECKPOINT_DIRS: dict[str, tuple[str, ...]] = {
    "text_encoder": ("text_encoder", "transformer"),
    "vision": ("text_encoder",),
    "transformer": ("transformer",),
    "vae_decoder": ("vae",),
    "vae_encoder": ("vae",),
}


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
        flash_attention=0 if component.startswith("vae_") else 2,
    )


class QwenImage21CraftPipeline(CraftExportPipeline):
    """Declare Qwen-Image 2.1 text, vision, 3-stage transformer, and VAE Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "qwen_image21",
        components: tuple[str, ...] = COMPONENTS,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        selected = tuple(components)
        resolved_weights = quantization_options(int8=False) if weight_options is None else weight_options
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection")
        if any(bit not in (4, 8) for group_opts in resolved_weights.values() for bit in group_opts.values()):
            raise ValueError("require 4/8-bit weights")
        self.components = selected
        self.weight_options = resolved_weights

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "weight_options": self.weight_options,
        }

    def _wrap_built_graph(self, built, *, bucket: str | int) -> CraftGraphSpec:
        weight_group = "transformer" if built.component.startswith("transformer_") else built.component
        bucket_slug = None if bucket == "__default__" else str(bucket)
        return CraftGraphSpec(
            component=built.component,
            bucket=bucket,
            name=format_graph_name(self.model_name, built.component, bucket_slug),
            weight_group=weight_group,
            program=built.program,
            registry=built.registry,
            compile_options=build_options(built.component),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _load_text_config(self) -> TextConfig:
        return TextConfig.from_dict(json.loads((self.model_dir / "text_encoder/config.json").read_text()))

    def _load_vision_config(self) -> VisionConfig:
        return VisionConfig.from_dict(json.loads((self.model_dir / "text_encoder/config.json").read_text()))

    def _load_dit_config(self) -> TransformerConfig:
        return TransformerConfig.from_dict(json.loads((self.model_dir / "transformer/config.json").read_text()))

    def _load_vae_config(self) -> VAEConfig:
        return VAEConfig.from_dict(json.loads((self.model_dir / "vae/config.json").read_text()))

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        text_length = _MODEL_CONFIG.input_sequence_length
        if "text_encoder" in self.components:
            entries.append(
                GraphEntry(
                    format_graph_name(self.model_name, "text_encoder"),
                    lambda: self._wrap_built_graph(
                        build_text_encoder(
                            self._load_text_config(),
                            self._load_dit_config(),
                            length=text_length,
                            cache_capacity=_MODEL_CONFIG.max_sequence_length,
                            **self.weight_options["text_encoder"],
                        ),
                        bucket="__default__",
                    ),
                )
            )
        if "vision" in self.components:
            for h, w in _MODEL_CONFIG.vision_grids:
                bucket = f"{w}x{h}"
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, "vision", bucket),
                        lambda grid=(h, w), key=bucket: self._wrap_built_graph(
                            build_vision(
                                self._load_vision_config(),
                                grid=grid,
                                max_grid_hw=_MODEL_CONFIG.vision_max_grid_hw,
                                **self.weight_options["vision"],
                            ),
                            bucket=key,
                        ),
                    )
                )
        if "transformer_prefix_text" in self.components:
            entries.append(
                GraphEntry(
                    format_graph_name(self.model_name, "transformer_prefix_text", str(text_length)),
                    lambda: self._wrap_built_graph(
                        build_prefix_text(
                            self._load_dit_config(),
                            length=text_length,
                            prefix_capacity=DIT_PREFIX_CAPACITY,
                            **self.weight_options["transformer"],
                        ),
                        bucket=text_length,
                    ),
                )
            )
        if "transformer_prefix_image" in self.components:
            entries.append(
                GraphEntry(
                    format_graph_name(self.model_name, "transformer_prefix_image", str(_PREFIX_IMAGE_TOKENS)),
                    lambda: self._wrap_built_graph(
                        build_prefix_image(
                            self._load_dit_config(),
                            length=_PREFIX_IMAGE_TOKENS,
                            prefix_capacity=DIT_PREFIX_CAPACITY,
                            **self.weight_options["transformer"],
                        ),
                        bucket=_PREFIX_IMAGE_TOKENS,
                    ),
                )
            )
        if "transformer_target_image" in self.components:
            entries.append(
                GraphEntry(
                    format_graph_name(self.model_name, "transformer_target_image", str(_TARGET_CAPACITY)),
                    lambda: self._wrap_built_graph(
                        build_dynamic_target(
                            self._load_dit_config(),
                            length=_TARGET_CAPACITY,
                            prefix_capacity=DIT_PREFIX_CAPACITY,
                            **self.weight_options["transformer"],
                        ),
                        bucket=_TARGET_CAPACITY,
                    ),
                )
            )
        if "vae_decoder" in self.components:
            entries.append(
                GraphEntry(
                    format_graph_name(self.model_name, "vae_decoder"),
                    lambda: self._wrap_built_graph(
                        build_vae_decoder(
                            self._load_vae_config(),
                            tile=_VAE_TILE,
                            **self.weight_options["vae"],
                        ),
                        bucket="__default__",
                    ),
                )
            )
        if "vae_encoder" in self.components:
            entries.append(
                GraphEntry(
                    format_graph_name(self.model_name, "vae_encoder"),
                    lambda: self._wrap_built_graph(
                        build_vae_encoder(
                            self._load_vae_config(),
                            tile=_VAE_TILE,
                            **self.weight_options["vae"],
                        ),
                        bucket="__default__",
                    ),
                )
            )
        return entries

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> QwenImageWeightResolver:
        return QwenImageWeightResolver.from_component(
            self.model_dir,
            registry,
            checkpoint_dirs=_WEIGHT_GROUP_CHECKPOINT_DIRS[weight_group],
            cache_dir=params_cache_dir,
        )

    def post_compile_check(
        self,
        weight_group: str,
        specs: tuple[CraftGraphSpec, ...],
        compiled: tuple[tir.CompiledGraph, ...],
    ) -> None:
        del specs
        if weight_group == "transformer":
            validate_cache_layouts(compiled)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        if "text_encoder" not in self.components:
            return {}
        raw = json.loads((self.model_dir / "text_encoder" / "config.json").read_text(encoding="utf-8"))
        text_cfg = raw.get("text_config", raw)
        return {
            "token_embedding.safetensors": LookupAsset(
                source="text_encoder.model.language_model.embed_tokens.weight",
                shape=(int(text_cfg["vocab_size"]), int(text_cfg["hidden_size"])),
            )
        }

    def materialize_assets(
        self,
        weight_group: str,
        resolver: QwenImageWeightResolver,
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
    """Build and materialize Qwen-Image 2.1's CraftBundle; the pipeline owns publication."""
    pipeline = QwenImage21CraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("mlir", "compile"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name")
    parser.add_argument("--cache-dir")
    parser.add_argument("--components", choices=COMPONENTS, nargs="+", default=COMPONENTS)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--quant-groups", type=parse_quant_groups)
    parser.add_argument("--emit-ir", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--max-concurrent", type=int, default=2, help="Maximum independent graph compiler processes")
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
    args["weight_options"] = quantization_options(
        int8=args.pop("int8"),
        quant_groups=args.pop("quant_groups"),
    )
    pipeline = QwenImage21CraftPipeline(**args)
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
