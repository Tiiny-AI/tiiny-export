"""Export the MOSS Whisper convolutional frontend as a CPU ONNX model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


OPSET_VERSION = 20
INPUT_NAME = "input_features"
OUTPUT_NAME = "hidden_states"
INPUT_SHAPE = (1, 80, 3000)
OUTPUT_SHAPE = (1, 1500, 1024)
_CONV_KEYS = (
    "model.whisper_encoder.conv1.weight",
    "model.whisper_encoder.conv1.bias",
    "model.whisper_encoder.conv2.weight",
    "model.whisper_encoder.conv2.bias",
)


def _load_conv_weights(model_dir: str | Path) -> dict[str, torch.Tensor]:
    root = Path(model_dir).expanduser().resolve()
    found: dict[str, torch.Tensor] = {}
    for sf_path in sorted(root.glob("*.safetensors")):
        with safe_open(str(sf_path), framework="pt", device="cpu") as st:
            keys = set(st.keys())
            for name in _CONV_KEYS:
                if name in keys and name not in found:
                    found[name] = st.get_tensor(name).to(dtype=torch.float32).contiguous()
        if len(found) == len(_CONV_KEYS):
            break
    missing = [name for name in _CONV_KEYS if name not in found]
    if missing:
        raise FileNotFoundError(f"Missing Whisper conv tensors in {root}: {missing}")
    return found


class MossWhisperConvCPU(nn.Module):
    """The two Whisper Conv1d layers, evaluated in float32 on CPU."""

    def __init__(self, weights: dict[str, torch.Tensor]) -> None:
        super().__init__()
        w1 = weights["model.whisper_encoder.conv1.weight"]
        b1 = weights["model.whisper_encoder.conv1.bias"]
        w2 = weights["model.whisper_encoder.conv2.weight"]
        b2 = weights["model.whisper_encoder.conv2.bias"]
        self.conv1 = nn.Conv1d(w1.shape[1], w1.shape[0], kernel_size=w1.shape[2], stride=1, padding=1, bias=True)
        self.conv2 = nn.Conv1d(w2.shape[1], w2.shape[0], kernel_size=w2.shape[2], stride=2, padding=1, bias=True)
        with torch.no_grad():
            self.conv1.weight.copy_(w1)
            self.conv1.bias.copy_(b1)
            self.conv2.weight.copy_(w2)
            self.conv2.bias.copy_(b2)

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        hidden_states = F.gelu(self.conv1(input_features))
        hidden_states = F.gelu(self.conv2(hidden_states))
        return hidden_states.permute(0, 2, 1).contiguous()


def get_expected_conv_cpu_onnx(*, model_name: str, output_dir: str) -> str:
    return str(Path(output_dir) / f"{model_name}_whisper_conv_cpu.onnx")


def _check_onnx(path: Path) -> None:
    model = onnx.load(str(path), load_external_data=True)
    onnx.checker.check_model(model)
    if len(model.graph.input) != 1 or len(model.graph.output) != 1:
        raise RuntimeError(
            "Unexpected MOSS Conv CPU ONNX interface: "
            f"inputs={len(model.graph.input)}, outputs={len(model.graph.output)}"
        )
    if model.graph.input[0].name != INPUT_NAME or model.graph.output[0].name != OUTPUT_NAME:
        raise RuntimeError(
            "Unexpected MOSS Conv CPU ONNX names: "
            f"input={model.graph.input[0].name!r}, output={model.graph.output[0].name!r}"
        )


def _validate_onnx_runtime(
    model: nn.Module,
    onnx_path: Path,
    input_features: torch.Tensor,
) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime is unavailable; skip MOSS Conv CPU ONNX validation")
        return

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        reference = model(input_features).cpu().numpy()
    actual = session.run([OUTPUT_NAME], {INPUT_NAME: input_features.cpu().numpy()})[0]
    if actual.shape != OUTPUT_SHAPE:
        raise RuntimeError(f"Unexpected MOSS Conv CPU ONNX output shape: expected {OUTPUT_SHAPE}, got {actual.shape}")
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

    model = MossWhisperConvCPU(_load_conv_weights(model_dir)).float().eval().cpu()

    torch.manual_seed(0)
    input_features = torch.randn(INPUT_SHAPE, dtype=torch.float32)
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

    _check_onnx(onnx_path)
    if validate:
        _validate_onnx_runtime(model, onnx_path, input_features)
    print(f"MOSS Whisper Conv CPU ONNX export finished: {onnx_path}")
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
    parser = argparse.ArgumentParser(description="Export MOSS Whisper Conv as CPU ONNX")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-name", default="moss_transcribe_diarize")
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
    "INPUT_SHAPE",
    "MossWhisperConvCPU",
    "OPSET_VERSION",
    "OUTPUT_NAME",
    "OUTPUT_SHAPE",
    "export_component",
    "export_conv_cpu_component",
    "get_expected_conv_cpu_onnx",
]
