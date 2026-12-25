"""PR-ready parity test for `xh2.moe_block` M=1 vs M>1 on XH2 ASIC.

Expresses the bug purely as a lack of row-0 parity between single-token (M=1)
and batched (M=8) execution of the mainline `tiiny_craft` native MoE op. No
model exporter (or PR-specific code) is used: the checkpoint is synthetic and
only mainline `tiiny_craft` / `tiiny_ir` / `tiiny_export.exporters.common.craft`
are imported.

Full diagnosis and generated-command evidence:
    docs/exporter/xh2_moe_block_m_parity_report.md

Run on an XH2 device with tiiny-export-env active:
    pytest -q tests/test_xh2_moe_m_parity.py
"""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

from tiiny_craft import nn
from tiiny_craft.backends.torch.moe import execute_moe
from tiiny_craft.runtime.session import Session
from tiiny_craft.weights.ssfp import SSFPExpertWeights, SSFPLinearWeights


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "docs" / "exporter"))
import repro_moe_m_parity as repro  # noqa: E402


class _Ref:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor


class _Session(Session):
    def acquire(self, ref, dtype=None, logical=False):
        return nullcontext(ref.tensor.to(dtype) if dtype else ref.tensor)

    def check(self, cond, msg):  # pragma: no cover - exercised by execute_moe
        if not bool(cond.all()):
            raise ValueError(msg)


def test_torch_reference_moe_is_row_independent() -> None:
    """Torch reference implementation has no M>1 drift (isolates bug to HMCC/HDPL)."""
    torch.manual_seed(0)
    hidden, inter, experts, topk = 2048, 512, 256, 8
    operator = nn.MoE(hidden, inter, experts, topk, bits=4, gated=True, activation_type="silu")._operator

    def proj(ci: int, co: int) -> SSFPLinearWeights:
        return SSFPLinearWeights(
            _Ref(torch.randn(experts, co, ci) * 0.01),
            _Ref(torch.ones(experts, co, ci)),
            _Ref(torch.zeros(experts, co)),
        )

    params = SSFPExpertWeights(gate=proj(hidden, inter), up=proj(hidden, inter), down=proj(inter, hidden))
    session = _Session({})
    x = torch.randn((1, 8, hidden))
    probs = torch.softmax(torch.randn(1, 8, experts), dim=-1)
    with torch.inference_mode():
        m1 = execute_moe(session, operator, x[:, :1], probs[:, :1], params)
        m8 = execute_moe(session, operator, x, probs, params)
    assert torch.equal(m1[0, 0], m8[0, 0])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "xh2.moe_block M>1 fuses 8 narrow K-chunk TE commands into 1 wide-row command, "
        "changing accumulation order by 1-2 ULP; see docs/exporter/xh2_moe_block_m_parity_report.md"
    ),
)
def test_xh2_moe_m1_vs_m8_row0_bitwise_parity(tmp_path: Path) -> None:
    """Native XH2 MoE must produce identical row-0 results for M=1 and M=8."""
    tiiny_runtime = pytest.importorskip("tiiny_runtime")
    try:
        weight_manager = tiiny_runtime.WeightManager(0)
    except Exception as exc:  # no XH2 device attached (host CI)
        pytest.skip(f"XH2 device unavailable: {exc}")

    model_dir = tmp_path / "checkpoint"
    output_dir = tmp_path / "package"
    repro.make_checkpoint(model_dir)
    repro.build_and_export(model_dir, output_dir, tmp_path / "cache")

    with tiiny_runtime.WeightPackage(str(output_dir / "weights.bin.json")) as package:
        package.install(weight_manager)
    option = tiiny_runtime.Option(weight_manager)
    models = {
        m: tiiny_runtime.load(str(output_dir / f"moe_m{m}_graph.strip.hmm"), option=option)
        for m in (1, 8)
    }
    torch.manual_seed(7)
    x = torch.randn((1, 8, repro.HIDDEN))
    results = {}
    for m, model in models.items():
        model.set_input(model.get_input_name(0), (x[:, :m] if m == 1 else x).numpy())
        model.run()
        model.sync()
        results[m] = torch.from_numpy(model.get_output(model.get_output_name(0)).numpy())
    a = results[1][0, 0].float()
    b = results[8][0, 0].float()
    maxdiff = (a - b).abs().max().item()
    assert torch.equal(a, b), f"xh2.moe_block row-0 M=1 vs M=8 maxdiff={maxdiff} (expected 0.0)"
