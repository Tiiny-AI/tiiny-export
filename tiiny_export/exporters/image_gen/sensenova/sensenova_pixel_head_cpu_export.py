"""Export the dynamic-grid SenseNova pixel head to CPU ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
from torch import nn
from torch.export import Dim


INPUT_NAMES = ["hidden_states"]
OUTPUT_NAMES = ["x_pred"]


def _parse_grid(value: str) -> tuple[int, int]:
    try:
        height, width = value.lower().split("x", maxsplit=1)
        grid = int(height), int(width)
    except (AttributeError, TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(f"Expected grid in HxW form, got {value!r}") from exc
    if grid[0] <= 0 or grid[1] <= 0:
        raise argparse.ArgumentTypeError(f"Grid dimensions must be positive, got {value!r}")
    return grid


class DynamicPixelHead(nn.Module):
    """Dynamic-grid CPU ONNX wrapper used by the U1.5 runtime.

    The input keeps height and width as real tensor dimensions so ONNX can
    represent them symbolically.  Its output matches the deployed pixel-head
    token ABI, while avoiding scalar shape inputs and value-dependent reshape
    logic inside the graph.
    """

    def __init__(self, decoder: nn.Module, output_patch_size: int = 32):
        super().__init__()
        self.decoder = decoder
        self.output_patch_size = int(output_patch_size)
        if self.output_patch_size <= 0:
            raise ValueError(
                f"Dynamic pixel-head output_patch_size must be positive, got {self.output_patch_size}"
            )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        token_grid_height = hidden_states.shape[1]
        token_grid_width = hidden_states.shape[2]
        image = self.decoder(hidden_states.permute(0, 3, 1, 2).contiguous())
        patch = self.output_patch_size
        image = image.reshape(
            image.shape[0],
            3,
            token_grid_height,
            patch,
            token_grid_width,
            patch,
        )
        return image.permute(0, 2, 4, 3, 5, 1).contiguous().reshape(
            image.shape[0],
            token_grid_height * token_grid_width,
            patch * patch * 3,
        )


def export_dynamic_onnx(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    hidden_size: int = 4096,
    output_patch_size: int = 32,
    example_grid: tuple[int, int] = (16, 16),
    min_grid: tuple[int, int] = (16, 16),
    max_grid: tuple[int, int] = (108, 108),
    dtype: str = "float32",
) -> str:
    """Export the dynamic-grid CPU ONNX used by the U1.5 runtime."""
    from tiiny_export.exporters.image_gen.sensenova.loading import load_prefixed_safetensors_state
    from tiiny_export.exporters.image_gen.sensenova.native.models.neo_unify.modeling_fm_modules import (
        ConvDecoder,
    )

    if output_patch_size != 32:
        raise ValueError(
            "SenseNova ConvDecoder has a fixed 2x2x8 upscale factor and requires "
            f"output_patch_size=32, got {output_patch_size}"
        )
    if any(low > sample or sample > high for low, sample, high in zip(min_grid, example_grid, max_grid)):
        raise ValueError(f"Example grid {example_grid} must be within dynamic range {min_grid}..{max_grid}")
    torch_dtype = {"float32": torch.float32, "float16": torch.float16}.get(dtype)
    if torch_dtype is None:
        raise ValueError(f"Unsupported dynamic pixel-head dtype {dtype!r}")

    decoder = ConvDecoder(input_dim=hidden_size).eval()
    state = load_prefixed_safetensors_state(model_dir, source_prefix="fm_modules.fm_head.")
    missing, unexpected = decoder.load_state_dict(state, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Failed to load SenseNova dynamic pixel head: missing={missing}, unexpected={unexpected}")
    model = DynamicPixelHead(decoder, output_patch_size=output_patch_size).to(dtype=torch_dtype).eval()
    example = torch.randn(1, example_grid[0], example_grid[1], hidden_size, dtype=torch_dtype)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    onnx_path = output_path / f"{model_name}_pixel_head_dynamic_{dtype}.onnx"
    torch.onnx.export(
        model,
        (example,),
        onnx_path,
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_shapes=[
            {
                1: Dim("token_grid_height", min=min_grid[0], max=max_grid[0]),
                2: Dim("token_grid_width", min=min_grid[1], max=max_grid[1]),
            }
        ],
        opset_version=21,
        dynamo=True,
        external_data=False,
    )
    onnx.checker.check_model(str(onnx_path))
    return str(onnx_path)


def export_dynamic_component(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    hidden_size: int = 4096,
    output_patch_size: int = 32,
    example_grid: tuple[int, int] = (64, 64),
    min_grid: tuple[int, int] = (16, 16),
    max_grid: tuple[int, int] = (108, 108),
    dtype: str = "float16",
    **kwargs,
) -> str:
    del kwargs
    return export_dynamic_onnx(
        model_dir=model_dir,
        model_name=model_name,
        output_dir=output_dir,
        hidden_size=hidden_size,
        output_patch_size=output_patch_size,
        example_grid=example_grid,
        min_grid=min_grid,
        max_grid=max_grid,
        dtype=dtype,
    )


def get_expected_dynamic_component_onnx(
    *,
    model_name: str,
    output_dir: str,
    dtype: str = "float16",
    **kwargs,
) -> str:
    del kwargs
    return str(Path(output_dir).absolute() / f"{model_name}_pixel_head_dynamic_{dtype}.onnx")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-name", default="sensenova")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--output-patch-size", type=int, default=32)
    parser.add_argument("--dynamic-dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--dynamic-example-grid", type=_parse_grid, default=(16, 16))
    parser.add_argument("--dynamic-min-grid", type=_parse_grid, default=(16, 16))
    parser.add_argument("--dynamic-max-grid", type=_parse_grid, default=(108, 108))
    args = parser.parse_args(argv)
    onnx_path = export_dynamic_onnx(
        model_dir=args.model_dir,
        model_name=args.model_name,
        output_dir=args.output_dir,
        hidden_size=args.hidden_size,
        output_patch_size=args.output_patch_size,
        example_grid=args.dynamic_example_grid,
        min_grid=args.dynamic_min_grid,
        max_grid=args.dynamic_max_grid,
        dtype=args.dynamic_dtype,
    )
    print(f"[saved] {onnx_path}")


if __name__ == "__main__":
    main()
