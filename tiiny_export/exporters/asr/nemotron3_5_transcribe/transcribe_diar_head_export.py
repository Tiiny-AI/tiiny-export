"""Dynamic CPU ONNX export for the Sortformer speaker head."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import Checkpoint


PREFIX = "perception.encoder.diarization_model.sortformer_modules."
INPUT_NAMES = ["encoder_features"]
OUTPUT_NAMES = ["speaker_probs"]
HEADS = ("encoder_proj", "first_hidden_to_hidden", "single_hidden_to_spks", "subpixel_upsample")
SUBSAMPLING = 8


def read_head_weights(model_dir: str) -> dict[str, torch.Tensor]:
    checkpoint = Checkpoint(model_dir)
    return {
        f"{name}.{leaf}": checkpoint.tensor(PREFIX + name + "." + leaf, torch.float32)
        for name in HEADS
        for leaf in ("weight", "bias")
    }


def _linear(weight: torch.Tensor, bias: torch.Tensor) -> nn.Linear:
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=True)
    layer.weight = nn.Parameter(weight, requires_grad=False)
    layer.bias = nn.Parameter(bias, requires_grad=False)
    return layer


class DiarHead(nn.Module):
    """FP32 Sortformer head: 512-d encoder frames -> [1, frames, 8] activity."""

    def __init__(self, weights: dict[str, torch.Tensor]) -> None:
        super().__init__()
        self.encoder_proj = _linear(weights["encoder_proj.weight"], weights["encoder_proj.bias"])
        conv_weight = weights["subpixel_upsample.weight"]
        self.subframe_dim = conv_weight.shape[0] // SUBSAMPLING
        self.subpixel_upsample = nn.Conv1d(
            conv_weight.shape[1], conv_weight.shape[0], conv_weight.shape[2], padding=1
        )
        self.subpixel_upsample.weight = nn.Parameter(conv_weight, requires_grad=False)
        self.subpixel_upsample.bias = nn.Parameter(weights["subpixel_upsample.bias"], requires_grad=False)
        self.first_hidden_to_hidden = _linear(
            weights["first_hidden_to_hidden.weight"], weights["first_hidden_to_hidden.bias"]
        )
        self.single_hidden_to_spks = _linear(
            weights["single_hidden_to_spks.weight"], weights["single_hidden_to_spks.bias"]
        )

    def forward(self, encoder_features: torch.Tensor) -> torch.Tensor:
        x = self.encoder_proj(encoder_features)
        x = self.subpixel_upsample(x.transpose(1, 2)).transpose(1, 2)
        x = F.relu(x).reshape(x.shape[0], -1, self.subframe_dim)
        x = F.relu(self.first_hidden_to_hidden(x))
        probs = torch.sigmoid(self.single_hidden_to_spks(x))
        return probs.reshape(probs.shape[0], -1, SUBSAMPLING, SUBSAMPLING).mean(2)


def export_onnx(module: DiarHead, path: str, *, example_frames: int = 16) -> str:
    output = Path(path).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(1, example_frames, module.encoder_proj.in_features, dtype=torch.float32)
    torch.onnx.export(
        module.eval(),
        (example,),
        str(output),
        input_names=INPUT_NAMES,
        output_names=OUTPUT_NAMES,
        dynamic_axes={"encoder_features": {1: "frames"}, "speaker_probs": {1: "frames"}},
        opset_version=18,
        dynamo=False,
        external_data=False,
        do_constant_folding=True,
    )
    import onnx

    model = onnx.load(str(output))
    dims = model.graph.output[0].type.tensor_type.shape.dim
    # ReduceMean over a -1-shaped reshape leaves these two axes symbolic.
    dims[0].dim_value = 1
    dims[2].dim_value = SUBSAMPLING
    onnx.checker.check_model(model)
    onnx.save(model, str(output))
    return str(output)


def get_expected_diar_head_onnx(*, model_name: str, output_dir: str) -> str:
    return str(Path(output_dir).absolute() / f"{model_name}_diar_head_dynamic_cpu.onnx")


def export_component(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    **_,
) -> str:
    module = DiarHead(read_head_weights(model_dir))
    return export_onnx(module, get_expected_diar_head_onnx(model_name=model_name, output_dir=output_dir))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--model-name", default="Nemotron-3.5-Transcribe")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    print(
        export_component(
            model_dir=args.model_dir,
            model_name=args.model_name,
            output_dir=args.output_dir,
        )
    )


def get_expected_onnx_files(argv: list[str]) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model-name", default="Nemotron-3.5-Transcribe")
    parser.add_argument("--output-dir", required=True)
    args, _ = parser.parse_known_args(argv)
    return [get_expected_diar_head_onnx(model_name=args.model_name, output_dir=args.output_dir)]


if __name__ == "__main__":
    main()
