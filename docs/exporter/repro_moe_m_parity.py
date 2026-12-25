"""Mainline-only reproducer for xh2.moe_block M=1 vs M=8 row-0 parity drift.

Requires only mainline `tiiny_craft`, `tiiny_ir`, `tiiny_export.exporters.common.craft`,
and a synthetic safetensors checkpoint generated in --model-dir. No model exporter
(or Qwen4 PR) is involved.

Usage (host, with tiiny-export-env / HMCC active):
    python docs/exporter/repro_moe_m_parity.py --model-dir /tmp/moe_repro --output-dir /tmp/moe_repro_out

Then on XH2 ASIC, load both generated HMMs with the same FP16 row-0 input and
compare outputs; the M=8 row-0 result differs from M=1 by 1 ULP (0.0009765625).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tiiny_ir as tir
import torch
from safetensors.torch import save_file

from tiiny_craft import CheckpointBinding, Tensor, TensorTransform, add, nn, softmax
from tiiny_export.exporters.common.craft import default_llm_build_options
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver


HIDDEN = 2048  # hidden size (>= 256 required by native MoE)
INTER = 512   # expert intermediate size
EXPERTS = 256  # experts
TOPK = 8    # top-k


def make_checkpoint(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    gate_up = (rng.standard_normal((EXPERTS, 2 * INTER, HIDDEN)) * 0.02).astype(np.float16)
    down = (rng.standard_normal((EXPERTS, HIDDEN, INTER)) * 0.02).astype(np.float16)
    router = (rng.standard_normal((EXPERTS, HIDDEN)) * 0.02).astype(np.float16)
    save_file(
        {
            "router.weight": torch.from_numpy(router),
            "experts.gate_up_proj": torch.from_numpy(gate_up),
            "experts.down_proj": torch.from_numpy(down),
        },
        str(model_dir / "model.safetensors"),
    )
    (model_dir / "model.safetensors.index.json").write_text(
        '{"metadata":{},"weight_map":{"router.weight":"model.safetensors",'
        '"experts.gate_up_proj":"model.safetensors",'
        '"experts.down_proj":"model.safetensors"}}\n'
    )


class MoEModel(nn.Model):
    def forward(self, hidden: Tensor) -> Tensor:
        sparse = self.experts(hidden, softmax(self.router(hidden), dim=-1))
        return add(sparse, hidden)

    def __init__(self) -> None:
        self.router = nn.Linear(HIDDEN, EXPERTS, bias=False, precision=None)
        self.experts = nn.MoE(HIDDEN, INTER, EXPERTS, TOPK, bits=4, gated=True, activation_type="silu")
        self.router.set_checkpoint_bindings({"weight": CheckpointBinding("router.weight", absolute=True)})
        self.experts.set_checkpoint_bindings(
            {
                "gate.weight": CheckpointBinding(
                    "experts.gate_up_proj",
                    transforms=(
                        TensorTransform("reshape", (EXPERTS, 2, INTER, HIDDEN)),
                        TensorTransform.select(axis=1, start=0, step=2),
                        TensorTransform("reshape", (EXPERTS, INTER, HIDDEN)),
                    ),
                    absolute=True,
                ),
                "up.weight": CheckpointBinding(
                    "experts.gate_up_proj",
                    transforms=(
                        TensorTransform("reshape", (EXPERTS, 2, INTER, HIDDEN)),
                        TensorTransform.select(axis=1, start=1, step=2),
                        TensorTransform("reshape", (EXPERTS, INTER, HIDDEN)),
                    ),
                    absolute=True,
                ),
                "down.weight": CheckpointBinding("experts.down_proj", absolute=True),
            }
        )


def build_and_export(model_dir: Path, output_dir: Path, cache_dir: Path) -> None:
    bindings = nn.ModelBindings()
    stage = bindings.bind_model(MoEModel())
    compiled = []
    for s in (1, 8):
        builder = tir.GraphBuilder({"hidden": tir.TensorSpec((1, s, HIDDEN))})
        hidden, = builder.inputs
        program = builder.build({"out": builder.call(stage, hidden, outputs=1)})
        plan = tir.capture_program(program)
        opts = default_llm_build_options(
            num_layers=40,
            cache_hmfp=False,
            opt_level=2,
            subgraph_level=0,
            intrinsic_mode=True,
            loop_layout=None,
        )
        compiled.append(tir.prepare(plan, options=opts, cache_dir=cache_dir, name=f"moe_m{s}"))
    resolver = CraftWeightResolver(model_dir, bindings.finish(), cache_dir=cache_dir)
    tir.export_package(compiled, resolver, output_dir)
    print(f"exported M=1 and M=8 to {output_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=None)
    args = ap.parse_args()
    make_checkpoint(args.model_dir)
    cache_dir = args.cache_dir or args.output_dir.with_name(args.output_dir.name + "_work")
    build_and_export(args.model_dir, args.output_dir, cache_dir)


if __name__ == "__main__":
    main()
