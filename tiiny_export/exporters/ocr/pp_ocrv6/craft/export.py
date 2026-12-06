"""PP-OCRv6 native Craft pipeline covering all recognition width buckets."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.core.diagnostics import run_context
from tiiny_export.exporters.common.craft import (
    CraftExportPipeline,
    CraftGraphSpec,
    CraftWeightResolver,
    format_graph_name,
)

from .text_recognition import PPOCRv6RecConfig, PPOCRv6RecGraph
from .weights import PPOCRv6WeightResolver


if TYPE_CHECKING:
    import tiiny_ir as tir


DEFAULT_WIDTHS: tuple[int, ...] = (320, 480, 640, 720, 960, 1280, 1600, 1920, 2560, 3200)


class PPOCRv6CraftPipeline(CraftExportPipeline):
    """Declare PP-OCRv6 text_recognition width-bucket graphs sharing one Conv+BN-folded weight package."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        widths: Sequence[int] = DEFAULT_WIDTHS,
        height: int = 48,
        batch_size: int = 1,
        int8: bool = False,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        width_tuple = tuple(int(w) for w in widths)
        if not width_tuple or len(set(width_tuple)) != len(width_tuple):
            raise ValueError(f"require nonempty distinct widths, got {widths!r}")
        self.widths = width_tuple
        self.height = int(height)
        self.batch_size = int(batch_size)
        self.int8 = bool(int8)

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "widths": list(self.widths),
            "height": self.height,
            "batch_size": self.batch_size,
            "int8": self.int8,
        }

    @cached_property
    def config(self) -> PPOCRv6RecConfig:
        return PPOCRv6RecConfig.from_model_dir(self.model_dir)

    @property
    def svtr_bits(self) -> Literal[4, 8] | None:
        return 8 if self.int8 else None

    def _compile_options(self) -> tir.BuildOptions:
        import tiiny_ir as tir

        return tir.BuildOptions(
            ncore=2,
            jobs=8,
            codegen_backend="cpp-v2",
            subgraph_repeat_hint=self.config.depth,
            opt_level=2,
            subgraph_level=0,
        )

    def build_graphs(self) -> list[CraftGraphSpec]:
        opts = self._compile_options()
        specs: list[CraftGraphSpec] = []
        for width in self.widths:
            built = PPOCRv6RecGraph(
                self.config,
                height=self.height,
                width=width,
                batch_size=self.batch_size,
                bits=self.svtr_bits,
            ).build()
            specs.append(
                CraftGraphSpec(
                    component="text_recognition",
                    bucket=width,
                    name=format_graph_name(self.model_name, "text_recognition", f"{self.height}x{width}"),
                    weight_group="text_recognition",
                    program=built.program,
                    registry=built.registry,
                    compile_options=opts,
                )
            )
        return specs

    def create_resolver(
        self,
        weight_group: str,
        registry: BindingRegistry,
        params_cache_dir: Path,
    ) -> CraftWeightResolver:
        del weight_group
        return PPOCRv6WeightResolver(self.model_dir, registry, cache_dir=params_cache_dir)


def export_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    widths: Sequence[int] = DEFAULT_WIDTHS,
    height: int = 48,
    batch_size: int = 1,
    int8: bool = False,
    debug_dir: str | None = None,
) -> Any:
    """Build and materialize PP-OCRv6's CraftBundle."""
    pipeline = PPOCRv6CraftPipeline(
        model_dir=model_dir,
        model_name=model_name,
        widths=widths,
        height=height,
        batch_size=batch_size,
        int8=int8,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)


def main(argv: list[str] | None = None) -> Any:
    parser = argparse.ArgumentParser(description="Inspect or compile PP-OCRv6 native Craft graphs")
    parser.add_argument("action", choices=("mlir", "compile"))
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name")
    parser.add_argument("--cache-dir")
    parser.add_argument("--widths", type=int, nargs="+", default=DEFAULT_WIDTHS)
    parser.add_argument("--height", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--int8", action="store_true")
    parser.add_argument("--emit-ir", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--max-concurrent", type=int, default=1)
    args = parser.parse_args(argv)
    output_dir = Path(args.output_dir)
    cache_dir = args.cache_dir or str(output_dir / "cache")
    model_name = args.model_name or Path(args.model_dir).resolve().name
    pipeline = PPOCRv6CraftPipeline(
        model_dir=args.model_dir,
        model_name=model_name,
        widths=tuple(args.widths),
        height=args.height,
        batch_size=args.batch_size,
        int8=args.int8,
    )
    with run_context(output_dir, {"action": args.action, "cache_dir": cache_dir}, max_concurrent=args.max_concurrent):
        if args.action == "mlir":
            return pipeline.export_mlir(output_dir)
        _, compiled, _ = pipeline.compile(
            cache_dir=cache_dir,
            debug_dir=output_dir / "ir",
            max_concurrent=args.max_concurrent,
            emit_ir=args.emit_ir,
        )
        return compiled


if __name__ == "__main__":
    main()
