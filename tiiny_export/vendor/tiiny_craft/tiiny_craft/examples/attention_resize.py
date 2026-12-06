"""Compile and run native attention/resize with nonuniform inputs against PyTorch."""

import argparse
import os
from pathlib import Path

import numpy as np
import tiiny_ir as tir
from mlir_hmcc import ir
from mlir_hmcc.dialects import hmir
from numpy.typing import NDArray

from .. import Resize2d, ScaledDotProductAttention, reshape
from .reports import SmokeReport


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", choices=("attention", "nearest", "bilinear"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(19)
    x = rng.uniform(-0.5, 0.5, 4096).astype(np.float16)
    k = rng.uniform(-0.5, 0.5, (1, 2, 32, 64)).astype(np.float16)
    v = rng.uniform(-1, 1, k.shape).astype(np.float16)
    mask = np.zeros((1, 1, 16, 32), np.float16)
    mask[..., 23:] = -65504

    def constant(data: NDArray[np.float16]) -> ir.Value:
        attr = ir.DenseElementsAttr.get(data)
        return hmir.ConstantOp(attr.type, attr).result

    @tir.block
    def compute(hidden: ir.Value) -> ir.Value:
        if args.operator == "attention":
            y = ScaledDotProductAttention()(reshape(hidden, (1, 4, 16, 64)), constant(k), constant(v), constant(mask))
        else:
            y = Resize2d((16, 4), mode=args.operator)(reshape(hidden, (1, 64, 8, 8)))
        return reshape(y, (4096,))

    report = SmokeReport(args.operator)
    try:
        compiled = tir.prepare(
            tir.for_loop(compute, shape=(4096,), capacity=1, steps=1),
            options=tir.BuildOptions(codegen_backend="cpp-v2"),
            cache_dir=output / "cache",
        )
        report.compiled = True
        artifact = compiled.export(output / "deployment")
        report.packaged = True
        report.hmm = str(artifact.hmm)
        if args.run:
            import torch
            from tcim.runner.runner import tcim_lite_env

            if args.operator == "attention":
                expected = torch.nn.functional.scaled_dot_product_attention(
                    torch.from_numpy(x.reshape(1, 4, 16, 64)).float(),
                    torch.from_numpy(np.repeat(k, 2, axis=1)).float(),
                    torch.from_numpy(np.repeat(v, 2, axis=1)).float(),
                    attn_mask=torch.from_numpy(mask).float(),
                ).numpy()
            else:
                expected = torch.nn.functional.interpolate(
                    torch.from_numpy(x.reshape(1, 64, 8, 8)).float(),
                    size=(16, 4),
                    mode=args.operator,
                    align_corners=False if args.operator == "bilinear" else None,
                ).numpy()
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
                actual = session.run(x).reshape(-1)
                del session
            expected = expected.reshape(-1)
            report.max_abs_error = float(np.max(np.abs(actual.astype(np.float32) - expected)))
            np.testing.assert_allclose(actual, expected, atol=0.004, rtol=0.02)
            report.numerical_validation = True
    except Exception as error:
        report.error = str(error)
        raise
    finally:
        (output / "result.json").write_text(report.to_json())
        print(report.to_json(), flush=True)


if __name__ == "__main__":
    main()
