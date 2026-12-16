"""CPU ONNX export helpers and packaged reference ONNX resolvers for Fun-CosyVoice3 RL."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


try:
    from torch.nn.utils.parametrizations import weight_norm
except ImportError:
    from torch.nn.utils import weight_norm


def load_state(model_dir: str | Path, filename: str) -> dict[str, torch.Tensor]:
    """Load a PyTorch checkpoint file from ``model_dir`` onto CPU."""
    path = Path(model_dir) / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


class CausalConv1d(nn.Conv1d):
    """Causal Conv1d used by CosyVoice3's ConvRNN F0 predictor."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        causal_type: str = "left",
        device=None,
        dtype=None,
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=1,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        assert stride == 1
        self.causal_padding = int((kernel_size * dilation - dilation) / 2) * 2 + (kernel_size + 1) % 2
        assert causal_type in ("left", "right")
        self.causal_type = causal_type

    def forward(self, x: torch.Tensor, cache: torch.Tensor = torch.zeros(0, 0, 0)) -> torch.Tensor:
        input_timestep = x.shape[2]
        if cache.size(2) == 0:
            cache = torch.zeros(x.shape[0], x.shape[1], self.causal_padding).to(x)
        assert cache.size(2) == self.causal_padding
        if self.causal_type == "left":
            x = torch.concat([cache, x], dim=2)
        else:
            x = torch.concat([x, cache], dim=2)
        x = super().forward(x)
        assert x.shape[2] == input_timestep
        return x


class CausalConvRNNF0Predictor(nn.Module):
    def __init__(self, num_class: int = 1, in_channels: int = 80, cond_channels: int = 512) -> None:
        super().__init__()
        self.num_class = num_class
        self.condnet = nn.Sequential(
            weight_norm(CausalConv1d(in_channels, cond_channels, kernel_size=4, causal_type="right")),
            nn.ELU(),
            weight_norm(CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")),
            nn.ELU(),
            weight_norm(CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")),
            nn.ELU(),
            weight_norm(CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")),
            nn.ELU(),
            weight_norm(CausalConv1d(cond_channels, cond_channels, kernel_size=3, causal_type="left")),
            nn.ELU(),
        )
        self.classifier = nn.Linear(in_features=cond_channels, out_features=self.num_class)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Always run in finalize=True mode: tracing finalize as a graph input drops
        # the final three frames in the right-lookahead branch.
        for layer in self.condnet:
            x = layer(x)
        x = x.transpose(1, 2)
        return torch.abs(self.classifier(x).squeeze(-1))


class FlowConditioning(nn.Module):
    """Source-equivalent offline CosyVoice3 flow conditioning."""

    def __init__(self) -> None:
        super().__init__()
        self.input_embedding = nn.Embedding(6561, 80)
        self.spk_embed_affine_layer = nn.Linear(192, 80)
        self.conv1 = nn.Conv1d(80, 1024, 4)
        self.conv2 = nn.Conv1d(1024, 80, 3)

    def forward(self, tokens: torch.Tensor, speaker_embedding: torch.Tensor):
        embedded = self.input_embedding(tokens)
        hidden = F.leaky_relu(self.conv1(F.pad(embedded.transpose(1, 2), (0, 3))))
        hidden = self.conv2(F.pad(hidden, (2, 0))).transpose(1, 2) + embedded
        mu = hidden.repeat_interleave(2, dim=1).transpose(1, 2)
        speaker = self.spk_embed_affine_layer(F.normalize(speaker_embedding, dim=1))
        return mu, speaker

    def load_flow(self, state: dict[str, torch.Tensor]) -> FlowConditioning:
        keys = self.state_dict()
        weights = {key: state["pre_lookahead_layer." + key] if key.startswith("conv") else state[key] for key in keys}
        self.load_state_dict(weights, strict=True)
        return self.eval()


def export_f0_predictor(*, model_dir: str, output_dir: str) -> str:
    """Export the FP32 Conv F0 predictor as dynamic-length CPU ONNX."""
    state = load_state(model_dir, "hift.pt")
    model = CausalConvRNNF0Predictor().eval().requires_grad_(False)
    model.load_state_dict(
        {key.removeprefix("f0_predictor."): value for key, value in state.items() if key.startswith("f0_predictor.")},
        strict=True,
    )
    model.float()
    destination = Path(output_dir) / "onnx" / "f0_predictor.onnx"
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        torch.zeros(1, 80, 64, dtype=torch.float32),
        str(destination),
        input_names=["mel"],
        output_names=["f0"],
        dynamic_axes={"mel": {2: "mel_frames"}, "f0": {1: "mel_frames"}},
        opset_version=18,
        dynamo=False,
    )
    return str(destination)


def export_conditioning(*, model_dir: str, output_dir: str) -> str:
    """Export the small CPU flow conditioner ONNX."""
    model = FlowConditioning().load_flow(load_state(model_dir, "flow.pt"))
    destination = Path(output_dir) / "onnx" / "conditioning.onnx"
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.zeros(1, 32, dtype=torch.long), torch.ones(1, 192)),
        str(destination),
        input_names=["tokens", "speaker_embedding"],
        output_names=["mu", "speaker"],
        dynamic_axes={"tokens": {1: "tokens"}, "mu": {2: "mel_frames"}},
        opset_version=18,
        dynamo=False,
    )
    return str(destination)


def export_speaker_encoder(*, model_dir: str, output_dir: str) -> str:
    """Return the packaged upstream CAMPPlus speaker encoder ONNX path."""
    del output_dir
    destination = Path(model_dir) / "campplus.onnx"
    if not destination.is_file():
        raise FileNotFoundError(destination)
    return str(destination)


def export_speech_tokenizer(*, model_dir: str, output_dir: str) -> str:
    """Return the packaged upstream speech tokenizer v3 ONNX path."""
    del output_dir
    destination = Path(model_dir) / "speech_tokenizer_v3.onnx"
    if not destination.is_file():
        raise FileNotFoundError(destination)
    return str(destination)
