"""Compile two shape buckets with a shared named constant, without opening a checkpoint."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import tiiny_ir as tir
from mlir_hmcc import ir

from .. import nn


class Normalization(nn.Model):
    def __init__(self, hidden_size: int) -> None:
        self.norm = nn.RMSNorm(hidden_size)

    def forward(self, hidden: ir.Value) -> ir.Value:
        return self.norm(hidden)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    model = Normalization(2560)
    compute = model.as_block()
    constants = (model.weights(prefix="model"),)
    graphs: list[tir.CompiledGraph] = []
    for tokens in (1, 16):
        prepared = tir.prepare(
            tir.for_loop(compute, shape=(1, tokens, 2560), capacity=1, steps=1, constants=constants),
            options=tir.BuildOptions(codegen_backend="cpp-v2", subgraph_level=0),
            name=f"tokens_{tokens}",
            cache_dir=directory / f"tokens_{tokens}",
        )
        graphs.append(prepared)
    plan = tir.plan_package(graphs)
    text = json.dumps(asdict(plan), default=str, indent=2)
    (directory / "weight_plan.json").write_text(text)
    print(
        f"Compiled {len(graphs)} graphs without checkpoint reads; "
        f"{sum(len(t.uses) for t in plan.transforms)} references, {len(plan.transforms)} transforms.",
        flush=True,
    )


if __name__ == "__main__":
    main()
