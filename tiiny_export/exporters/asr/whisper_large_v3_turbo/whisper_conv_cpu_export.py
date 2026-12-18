"""Export the Whisper convolutional frontend as a CPU ONNX model.

The two ``Conv1d`` layers plus GELU and the ``(B, C, T) -> (B, T, C)`` permute
run in float32 on the host.  They account for well under 2% of the encoder MACs
and hold the only convolution in the model, so keeping them off the NPU avoids
quantising a 128-channel strided convolution.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from .load import load_whisper_encoder


OPSET_VERSION = 20
INPUT_NAME = "input_features"
OUTPUT_NAME = "hidden_states"


class WhisperConvCPU(nn.Module):
    """The two Whisper Conv1d layers, evaluated in float32 on CPU."""

    def __init__(self, whisper_encoder: nn.Module) -> None:
        super().__init__()
        self.conv1 = whisper_encoder.conv1
        self.conv2 = whisper_encoder.conv2

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        hidden_states = F.gelu(self.conv1(input_features))
        hidden_states = F.gelu(self.conv2(hidden_states))
        return hidden_states.permute(0, 2, 1).contiguous()


def get_expected_conv_cpu_onnx(*, model_name: str, output_dir: str) -> str:
    return str(Path(output_dir) / f"{model_name}_whisper_conv_cpu.onnx")


def _declared_shapes(whisper_encoder: nn.Module) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Derive the fixed conv I/O shapes from the checkpoint itself.

    A 30-second window at 16 kHz is 3000 mel frames, which the strided conv2
    halves to the 1500 encoder positions.
    """
    config = whisper_encoder.config
    mel_frames = config.max_source_positions * whisper_encoder.conv1.stride[0] * whisper_encoder.conv2.stride[0]
    return (
        (1, config.num_mel_bins, mel_frames),
        (1, config.max_source_positions, config.d_model),
    )


def _onnx_shape(value_info: onnx.ValueInfoProto) -> tuple[int | str, ...]:
    tensor_type = value_info.type.tensor_type
    dims: list[int | str] = []
    for dim in tensor_type.shape.dim:
        dims.append(dim.dim_value if dim.HasField("dim_value") else dim.dim_param)
    return tuple(dims)


def _check_onnx(path: Path, input_shape: tuple[int, ...], output_shape: tuple[int, ...]) -> None:
    model = onnx.load(str(path), load_external_data=True)
    onnx.checker.check_model(model)
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise RuntimeError(
            "Unexpected Whisper Conv CPU ONNX interface: "
            f"inputs={len(model.graph.input)}, outputs={len(model.graph.output)}"
        )
    if model.graph.input[0].name != INPUT_NAME or model.graph.output[0].name != OUTPUT_NAME:
        raise RuntimeError(
            "Unexpected Whisper Conv CPU ONNX names: "
            f"input={model.graph.input[0].name!r}, output={model.graph.output[0].name!r}"
        )
    actual_input = _onnx_shape(model.graph.input[0])
    actual_output = _onnx_shape(model.graph.output[0])
    if actual_input != tuple(input_shape) or actual_output != tuple(output_shape):
        raise RuntimeError(
            "Unexpected Whisper Conv CPU ONNX shapes: "
            f"input={actual_input} (expected {tuple(input_shape)}), "
            f"output={actual_output} (expected {tuple(output_shape)})"
        )


def _validate_onnx_runtime(
    model: nn.Module,
    onnx_path: Path,
    input_features: torch.Tensor,
    output_shape: tuple[int, ...],
) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime is unavailable; skip Whisper Conv CPU ONNX validation")
        return

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        reference = model(input_features).cpu().numpy()
    actual = session.run([OUTPUT_NAME], {INPUT_NAME: input_features.cpu().numpy()})[0]
    if actual.shape != tuple(output_shape):
        raise RuntimeError(
            f"Unexpected Whisper Conv CPU ONNX output shape: expected {tuple(output_shape)}, got {actual.shape}"
        )
    np.testing.assert_allclose(actual, reference, rtol=2e-4, atol=2e-5)


def export_conv_cpu_component(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    validate: bool = True,
) -> str:
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    # Load the checkpoint in fp16 to bound peak memory, then keep only the two
    # small Conv layers and promote those weights to CPU float32.
    whisper_encoder = load_whisper_encoder(model_dir, device_map="cpu", torch_dtype=torch.float16)
    input_shape, output_shape = _declared_shapes(whisper_encoder)
    model = WhisperConvCPU(whisper_encoder).float().eval().cpu()
    del whisper_encoder

    torch.manual_seed(0)
    input_features = torch.randn(input_shape, dtype=torch.float32)
    onnx_path = Path(
        get_expected_conv_cpu_onnx(
            model_name=model_name,
            output_dir=str(output_path),
        )
    )
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (input_features,),
            str(onnx_path),
            input_names=[INPUT_NAME],
            output_names=[OUTPUT_NAME],
            export_params=True,
            external_data=False,
            do_constant_folding=True,
            opset_version=OPSET_VERSION,
            verbose=False,
        )

    _check_onnx(onnx_path, input_shape, output_shape)
    if validate:
        _validate_onnx_runtime(model, onnx_path, input_features, output_shape)
    print(f"Whisper Conv CPU ONNX export finished: {onnx_path}")
    return str(onnx_path)


def export_component(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    validate: bool = True,
) -> str:
    return export_conv_cpu_component(
        model_dir=model_dir,
        model_name=model_name,
        output_dir=output_dir,
        validate=validate,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export the Whisper conv frontend as CPU ONNX")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-name", default="whisper-large-v3-turbo")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args(argv)
    export_conv_cpu_component(
        model_dir=args.model_dir,
        model_name=args.model_name,
        output_dir=args.output_dir,
        validate=not args.no_validate,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "INPUT_NAME",
    "OPSET_VERSION",
    "OUTPUT_NAME",
    "WhisperConvCPU",
    "export_component",
    "export_conv_cpu_component",
    "get_expected_conv_cpu_onnx",
]
