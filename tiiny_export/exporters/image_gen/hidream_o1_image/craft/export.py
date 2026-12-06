"""Export and compile HiDream-O1-Image Dev Craft graphs (prefill, denoiser, reference, vision)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import tiiny_ir as tir
import torch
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
from tiiny_export.exporters.image_gen.hidream_o1_image.craft.denoiser import DenoiserConfig
from tiiny_export.exporters.image_gen.hidream_o1_image.craft.dynamic_denoiser import (
    build_dynamic_denoiser,
    build_dynamic_reference_denoiser,
    build_reference_text_prefill,
    build_text_prefill,
    hidream_cached_capacities,
)
from tiiny_export.exporters.image_gen.hidream_o1_image.craft.specs import (
    COMPONENTS,
    DENOISER_COMPONENTS,
    quantization_options,
)
from tiiny_export.exporters.image_gen.hidream_o1_image.craft.vision import VisionConfig, build_vision
from tiiny_export.exporters.image_gen.hidream_o1_image.craft.weights import HiDreamWeightResolver


IMAGE_TOKEN_BUCKETS = (4224,)
REFERENCE_IMAGE_TOKEN_BUCKETS = ((4224, 10240),)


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
        flash_attention=2,
        llm_opt=False,
    )


class HiDreamO1CraftPipeline(CraftExportPipeline):
    """Declare HiDream-O1-Image Dev text_prefill, denoiser, reference, and vision Craft graphs."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str = "hidream_o1_image_dev",
        components: tuple[str, ...] = COMPONENTS,
        text_sequence_length: int = 1024,
        reference_prefix_capacity: int = 2560,
        image_token_buckets: tuple[int, ...] = IMAGE_TOKEN_BUCKETS,
        reference_image_token_buckets: tuple[tuple[int, int], ...] = REFERENCE_IMAGE_TOKEN_BUCKETS,
        max_patch_tokens: int = 576,
        bits: int = 8,
        weight_options: dict[str, dict[str, int]] | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        if type(bits) is not int or bits not in (4, 8):
            raise ValueError("weight precision must be 4 or 8 bits")
        selected = tuple(components)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(COMPONENTS):
            raise ValueError("components must be a nonempty, unique selection of HiDream components")
        buckets = tuple(int(cap) for cap in image_token_buckets)
        ref_buckets = tuple((int(tgt), int(ref)) for tgt, ref in reference_image_token_buckets)
        if not buckets or len(set(buckets)) != len(buckets):
            raise ValueError("image_token_buckets must be nonempty and unique")
        if not ref_buckets or len({tgt for tgt, _ in ref_buckets}) != len(ref_buckets):
            raise ValueError("reference_image_token_buckets must be nonempty with unique target capacities")
        self.components = selected
        self.text_sequence_length = int(text_sequence_length)
        self.reference_prefix_capacity = int(reference_prefix_capacity)
        self.image_token_buckets = buckets
        self.reference_image_token_buckets = ref_buckets
        self.max_patch_tokens = int(max_patch_tokens)
        self.bits = bits
        self.weight_options = quantization_options(int8=bits == 8) if weight_options is None else weight_options

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "components": list(self.components),
            "text_sequence_length": self.text_sequence_length,
            "reference_prefix_capacity": self.reference_prefix_capacity,
            "image_token_buckets": list(self.image_token_buckets),
            "reference_image_token_buckets": [list(pair) for pair in self.reference_image_token_buckets],
            "max_patch_tokens": self.max_patch_tokens,
            "bits": self.bits,
            "weight_options": self.weight_options,
        }

    def _load_root_config(self) -> dict:
        return json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))

    def _build_text_prefill_spec(self) -> CraftGraphSpec:
        cfg = DenoiserConfig.from_dict(self._load_root_config())
        max_image = max(self.image_token_buckets)
        built = build_text_prefill(
            cfg,
            text_sequence_length=self.text_sequence_length,
            image_token_capacity=max_image,
            **self.weight_options["text_prefill"],
        )
        return CraftGraphSpec(
            component="text_prefill",
            bucket="__default__",
            name=format_graph_name(self.model_name, built.name),
            weight_group="denoiser",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("text_prefill"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_denoiser_spec(self, capacity: int) -> CraftGraphSpec:
        cfg = DenoiserConfig.from_dict(self._load_root_config())
        built = build_dynamic_denoiser(
            cfg,
            text_sequence_length=self.text_sequence_length,
            image_token_capacity=capacity,
            **self.weight_options["denoiser"],
        )
        return CraftGraphSpec(
            component="denoiser",
            bucket=capacity,
            name=format_graph_name(self.model_name, built.name),
            weight_group="denoiser",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("denoiser"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_reference_text_prefill_spec(self) -> CraftGraphSpec:
        cfg = DenoiserConfig.from_dict(self._load_root_config())
        max_tgt, max_ref = max(self.reference_image_token_buckets, key=lambda pair: pair[0] + pair[1])
        built = build_reference_text_prefill(
            cfg,
            text_sequence_length=self.reference_prefix_capacity,
            target_image_token_capacity=max_tgt,
            reference_image_token_capacity=max_ref,
            **self.weight_options["reference_text_prefill"],
        )
        return CraftGraphSpec(
            component="reference_text_prefill",
            bucket="__default__",
            name=format_graph_name(self.model_name, built.name),
            weight_group="denoiser",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("reference_text_prefill"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_reference_denoiser_spec(self, target_capacity: int, reference_capacity: int) -> CraftGraphSpec:
        cfg = DenoiserConfig.from_dict(self._load_root_config())
        built = build_dynamic_reference_denoiser(
            cfg,
            text_sequence_length=self.reference_prefix_capacity,
            target_image_token_capacity=target_capacity,
            reference_image_token_capacity=reference_capacity,
            **self.weight_options["reference_denoiser"],
        )
        return CraftGraphSpec(
            component="reference_denoiser",
            bucket=target_capacity,
            name=format_graph_name(self.model_name, built.name),
            weight_group="denoiser",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("reference_denoiser"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def _build_vision_spec(self) -> CraftGraphSpec:
        cfg = VisionConfig.from_dict(self._load_root_config())
        built = build_vision(
            cfg,
            max_patch_tokens=self.max_patch_tokens,
            **self.weight_options["vision"],
        )
        return CraftGraphSpec(
            component="vision",
            bucket="__default__",
            name=format_graph_name(self.model_name, built.name),
            weight_group="vision",
            program=built.program,
            registry=built.registry,
            compile_options=build_options("vision"),
            inputs=built.inputs,
            outputs=built.outputs,
        )

    def graph_entries(self) -> list[GraphEntry]:
        entries: list[GraphEntry] = []
        for component in self.components:
            if component == "text_prefill":
                _, _, cache_cap = hidream_cached_capacities(
                    prefix_length=self.text_sequence_length,
                    pixel_capacity=max(self.image_token_buckets),
                )
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"text_prefill_t{self.text_sequence_length}_c{cache_cap}"),
                        self._build_text_prefill_spec,
                    )
                )
            elif component == "denoiser":
                for cap in self.image_token_buckets:
                    entries.append(
                        GraphEntry(
                            format_graph_name(self.model_name, f"denoiser_t{self.text_sequence_length}_i{cap}"),
                            lambda c=cap: self._build_denoiser_spec(c),
                        )
                    )
            elif component == "reference_text_prefill":
                max_tgt, max_ref = max(self.reference_image_token_buckets, key=lambda pair: pair[0] + pair[1])
                _, _, ref_cache_cap = hidream_cached_capacities(
                    prefix_length=self.reference_prefix_capacity,
                    pixel_capacity=max_tgt + max_ref,
                )
                entries.append(
                    GraphEntry(
                        format_graph_name(
                            self.model_name,
                            f"reference_text_prefill_t{self.reference_prefix_capacity}_c{ref_cache_cap}",
                        ),
                        self._build_reference_text_prefill_spec,
                    )
                )
            elif component == "reference_denoiser":
                for tgt, ref in self.reference_image_token_buckets:
                    entries.append(
                        GraphEntry(
                            format_graph_name(
                                self.model_name, f"reference_denoiser_t{self.reference_prefix_capacity}_i{tgt}_r{ref}"
                            ),
                            lambda t=tgt, r=ref: self._build_reference_denoiser_spec(t, r),
                        )
                    )
            elif component == "vision":
                entries.append(
                    GraphEntry(
                        format_graph_name(self.model_name, f"vision_p{self.max_patch_tokens}"),
                        self._build_vision_spec,
                    )
                )
        return entries

    def create_resolver(self, weight_group: str, registry, params_cache_dir: Path):
        del weight_group
        return HiDreamWeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)

    def lookup_assets(self) -> dict[str, LookupAsset]:
        assets: dict[str, LookupAsset] = {}
        root_cfg = self._load_root_config()
        if any(comp in self.components for comp in DENOISER_COMPONENTS):
            cfg = DenoiserConfig.from_dict(root_cfg)
            assets["token_embedding.safetensors"] = LookupAsset(
                "model.language_model.embed_tokens.weight",
                (cfg.vocab_size, cfg.hidden_size),
            )
        return assets

    def materialize_assets(self, weight_group: str, resolver, bundle_root: Path) -> dict[str, dict[str, str]]:
        if weight_group == "denoiser":
            decl = self.lookup_assets().get("token_embedding.safetensors")
            if decl is None:
                return {}
            return {
                "denoiser": materialize_lookup_assets(
                    resolver, {"token_embedding.safetensors": decl}, bundle_root
                )
            }
        if weight_group == "vision":
            root = Path(bundle_root).resolve()
            root.mkdir(parents=True, exist_ok=True)
            weight = (
                torch.from_numpy(resolver.read_checkpoint("model.visual.patch_embed.proj.weight").copy())
                .to(torch.float16)
                .contiguous()
            )
            bias = (
                torch.from_numpy(resolver.read_checkpoint("model.visual.patch_embed.proj.bias").copy())
                .to(torch.float16)
                .contiguous()
            )
            if not (torch.isfinite(weight).all() and torch.isfinite(bias).all()):
                raise ValueError("HiDream vision patch_embed tensors must be finite")
            save_file({"weight": weight, "bias": bias}, str(root / "vision_patch_embed.safetensors"))
            return {"vision": {"vision_patch_embed.safetensors": "vision_patch_embed.safetensors"}}
        return {}


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    debug_dir: str | None = None,
    **options,
):
    """Build and materialize HiDream-O1-Image Dev's CraftBundle; the pipeline owns publication."""
    pipeline = HiDreamO1CraftPipeline(model_dir=model_dir, model_name=model_name, **options)
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def _pair(value: str) -> tuple[int, int]:
    try:
        first, second = (int(part) for part in value.lower().split(":"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected TARGET:REFERENCE") from error
    return first, second


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect or compile HiDream-O1-Image Dev Craft graphs; "
            "use tiiny-export for runtime packages"
        )
    )
    commands = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-dir", required=True)
    common.add_argument("--output-dir", required=True)
    common.add_argument("--model-name", default="hidream_o1_image_dev")
    common.add_argument("--components", nargs="+", choices=COMPONENTS, default=list(COMPONENTS))
    common.add_argument("--text-sequence-length", type=int, default=1024)
    common.add_argument("--reference-prefix-capacity", type=int, default=2560)
    common.add_argument("--image-token-buckets", nargs="+", type=int, default=list(IMAGE_TOKEN_BUCKETS))
    common.add_argument(
        "--reference-image-token-buckets",
        nargs="+",
        type=_pair,
        default=list(REFERENCE_IMAGE_TOKEN_BUCKETS),
        metavar="TARGET:REFERENCE",
    )
    common.add_argument("--max-patch-tokens", type=int, default=576)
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
    pipeline = HiDreamO1CraftPipeline(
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
