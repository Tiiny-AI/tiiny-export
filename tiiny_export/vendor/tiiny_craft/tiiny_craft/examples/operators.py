"""Compile small real operators and optionally compare ISIM results with exact references."""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tiiny_ir as tir
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir

from .. import HMFP, Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, Linear, reshape
from ..ops.conv import _Conv
from .reports import SmokeReport


@dataclass(frozen=True)
class ConvCase:
    operator: _Conv
    input_shape: tuple[int, ...]
    weight_shape: tuple[int, ...]


def constant(shape: tuple[int, ...]) -> ir.Value:
    dtype = ir.RankedTensorType.get(shape, ir.F16Type.get())
    value = ir.DenseElementsAttr.get_splat(dtype, ir.FloatAttr.get(ir.F16Type.get(), 0.125))
    return hmir.ConstantOp(dtype, value).result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--operator",
        choices=("linear", "conv1d", "conv2d", "conv3d", "transpose1d", "transpose2d", "grouped2d"),
        required=True,
    )
    parser.add_argument("--run", action="store_true", help="Run the compiled HMM in XH2 ISIM")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    precision = HMFP(16, 8)
    cases: dict[str, ConvCase] = {
        "conv3d": ConvCase(Conv3d(64, 64, 3, padding=1, precision=precision), (1, 64, 4, 4, 4), (64, 64, 3, 3, 3)),
        "transpose1d": ConvCase(
            ConvTranspose1d(64, 32, 3, stride=2, padding=1, output_padding=1, precision=precision),
            (1, 64, 64),
            (64, 32, 3),
        ),
        "transpose2d": ConvCase(
            ConvTranspose2d(64, 16, 3, stride=2, padding=1, output_padding=1, precision=precision),
            (1, 64, 8, 8),
            (64, 16, 3, 3),
        ),
        "grouped2d": ConvCase(
            Conv2d(128, 128, 3, padding=2, dilation=2, groups=2, precision=precision), (1, 128, 4, 8), (128, 64, 3, 3)
        ),
    }
    x_data = np.ones(4096, dtype=np.float16)
    if args.operator in cases:
        case = cases[args.operator]
        operator, input_shape, weight_shape = case.operator, case.input_shape, case.weight_shape
        rng = np.random.default_rng(17)
        x_data = (rng.integers(-2, 3, size=4096) / 8).astype(np.float16)
        w_data = (rng.integers(-2, 3, size=weight_shape) / 8).astype(np.float16)
        b_data = (rng.integers(-2, 3, size=operator.out_channels) / 8).astype(np.float16)

    @tir.block
    def compute(hidden: ir.Value) -> ir.Value:
        if args.operator in cases:
            weight = ir.DenseElementsAttr.get(w_data)
            bias = ir.DenseElementsAttr.get(b_data)
            y = operator(
                reshape(hidden, input_shape),
                hmir.ConstantOp(weight.type, weight).result,
                hmir.ConstantOp(bias.type, bias).result,
            )
        elif args.operator == "linear":
            x = reshape(hidden, (1, 64, 64))
            y = Linear(64, 64, precision)(x, constant((64, 64)))
        elif args.operator == "conv1d":
            x = reshape(hidden, (1, 64, 64))
            y = Conv1d(64, 64, 3, padding=1, precision=precision)(x, constant((64, 64, 3)))
        else:
            x = reshape(hidden, (1, 64, 8, 8))
            y = Conv2d(64, 64, 3, padding=1, precision=precision)(x, constant((64, 64, 3, 3)))
        return reshape(y, (4096,))

    program = tir.for_loop(compute, shape=(4096,), capacity=1, steps=1)
    report = SmokeReport(args.operator)
    try:
        compiled = tir.prepare(
            program, options=tir.BuildOptions(codegen_backend="cpp-v2"), cache_dir=args.output_dir / "cache"
        )
        report.compiled = True
        report.kernel = str(compiled.kernel)
        artifact = compiled.export(args.output_dir / "deployment")
        report.packaged = True
        report.hmm = str(artifact.hmm)
        if args.run:
            from tcim.runner.runner import tcim_lite_env

            with tcim_lite_env(
                os.environ["TCIM_RUNTIME_PATH"],
                os.environ["HDPL_PATH"],
                os.environ["ISIM_PATH"],
                "xh2",
                "v2",
                "isim",
                600000,
            ):
                session = artifact.load()
                actual = session.run(x_data)
                if args.operator in cases:
                    import torch

                    name = f"conv{'_transpose' if operator.transposed else ''}{operator.rank}d"
                    function = getattr(torch.nn.functional, name)
                    x_ref = torch.from_numpy(x_data.reshape(input_shape)).float()
                    w_ref, b_ref = torch.from_numpy(w_data).float(), torch.from_numpy(b_data).float()
                    if operator.transposed:
                        expected = (
                            function(
                                x_ref,
                                w_ref,
                                b_ref,
                                stride=operator.stride,
                                padding=operator.padding,
                                output_padding=operator.output_padding,
                                groups=operator.groups,
                                dilation=operator.dilation,
                            )
                            .numpy()
                            .astype(np.float16)
                        )
                    else:
                        expected = function(
                            x_ref,
                            w_ref,
                            b_ref,
                            stride=operator.stride,
                            padding=operator.padding,
                            dilation=operator.dilation,
                            groups=operator.groups,
                        ).numpy()
                        expected = expected.astype(np.float16)
                elif args.operator == "linear":
                    expected = np.full(4096, 8, np.float16)
                elif args.operator == "conv1d":
                    expected = np.full((1, 64, 64), 24, np.float16)
                    expected[:, :, [0, -1]] = 16
                else:
                    counts = np.full(8, 3)
                    counts[[0, -1]] = 2
                    expected = np.broadcast_to(8 * counts[:, None] * counts[None, :], (1, 64, 8, 8))
                np.testing.assert_array_equal(actual.reshape(-1), expected.reshape(-1))
                report.numerical_validation = True
                report.max_abs_error = 0.0
                del session
    except Exception as error:
        report.error = str(error)
        raise
    finally:
        (args.output_dir / "result.json").write_text(report.to_json())
        print(report.to_json(), flush=True)


if __name__ == "__main__":
    main()
