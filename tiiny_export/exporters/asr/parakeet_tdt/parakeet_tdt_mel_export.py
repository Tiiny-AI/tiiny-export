"""Export the NeMo log-mel frontend as a dynamically shaped CPU ONNX model.

The single artifact serves every bucket, because bucketing is a runtime decision
taken after the frontend has run:

    waveform (1, T)  ->  mel (1, 128, T // 160 + 1),  mel_valid (1, T // 160 + 1)
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from tiiny_export.exporters.asr.parakeet_tdt.specs import (
    HOP_LENGTH,
    LOG_GUARD_VALUE,
    N_FFT,
    N_MELS,
    NORM_EPS,
    PREEMPH,
    WIN_LENGTH,
)


OPSET_VERSION = 21
INPUT_NAME = "waveform"
OUTPUT_NAMES = ["mel", "mel_valid"]
# NeMo's per-feature normalisation rejects a two-frame input (std over n-1 frames),
# so anything shorter is not a valid waveform for this model; the upper bound is
# the largest bucket.
MIN_SAMPLES = 2 * HOP_LENGTH
MAX_SAMPLES = 960000
_WINDOW_OFFSET = (N_FFT - WIN_LENGTH) // 2


class ParakeetTDTMelFrontend(nn.Module):
    """``waveform (1, T)`` -> ``mel (1, 128, F)``, ``mel_valid (1, F)`` with ``F = T // 160 + 1``."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("dft_real", torch.zeros(N_FFT // 2 + 1, 1, N_FFT))
        self.register_buffer("dft_imag", torch.zeros(N_FFT // 2 + 1, 1, N_FFT))
        self.register_buffer("fb", torch.zeros(1, N_MELS, N_FFT // 2 + 1))
        self._rebuild_basis(torch.hann_window(WIN_LENGTH, periodic=False))

    def _rebuild_basis(self, window: torch.Tensor) -> None:
        if tuple(window.shape) != (WIN_LENGTH,):
            raise ValueError(f"expected analysis window ({WIN_LENGTH},), got {tuple(window.shape)}")
        frame = torch.zeros(N_FFT, dtype=torch.float32)
        frame[_WINDOW_OFFSET : _WINDOW_OFFSET + WIN_LENGTH] = window.to(torch.float32)

        index = torch.arange(N_FFT, dtype=torch.int64).unsqueeze(0)
        freq = torch.arange(N_FFT // 2 + 1, dtype=torch.int64).unsqueeze(1)
        phase = ((freq * index) % N_FFT).double()
        angle = 2.0 * math.pi * phase / N_FFT
        with torch.no_grad():
            self.dft_real.copy_((torch.cos(angle) * frame.double()).unsqueeze(1).float())
            self.dft_imag.copy_((torch.sin(angle) * frame.double()).unsqueeze(1).float())

    def _stft_power(self, waveform: torch.Tensor) -> torch.Tensor:
        padded = F.pad(waveform.unsqueeze(1), (N_FFT // 2, N_FFT // 2))
        real = F.conv1d(padded, self.dft_real, stride=HOP_LENGTH)
        imag = F.conv1d(padded, self.dft_imag, stride=HOP_LENGTH)
        return real * real + imag * imag

    def forward(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid_frames = waveform.shape[1] // HOP_LENGTH
        frames = valid_frames + 1

        emphasized = torch.cat((waveform[:, :1], waveform[:, 1:] - PREEMPH * waveform[:, :-1]), dim=1)
        power = self._stft_power(emphasized)
        mel = torch.matmul(self.fb.to(power.dtype), power)
        mel = torch.log(mel + LOG_GUARD_VALUE)

        index = torch.arange(frames, device=waveform.device)
        frame_valid = (index < valid_frames).to(mel.dtype).unsqueeze(0).unsqueeze(0)
        denominator = frame_valid.sum(dim=(0, 1, 2)).clamp_min(1)

        reference = mel[:, :, :1] * (denominator > 0).to(mel.dtype)
        centered = (mel - reference) * frame_valid
        mean = reference + centered.sum(dim=2, keepdim=True) / denominator
        variance = (((mel - mean) ** 2) * frame_valid).sum(dim=2, keepdim=True) / (denominator - 1.0)
        std = torch.sqrt(variance)
        std = torch.nan_to_num(std, nan=0.0) + NORM_EPS

        mel = mel * frame_valid
        mel = (mel - mean) / std
        mel = mel * frame_valid
        return mel, frame_valid.squeeze(1)

    def load_checkpoint_buffers(self, *, fb: torch.Tensor, window: torch.Tensor) -> None:
        expected = (N_MELS, N_FFT // 2 + 1)
        if tuple(fb.shape) != expected:
            raise ValueError(f"expected mel filterbank {expected}, got {tuple(fb.shape)}")
        with torch.no_grad():
            self.fb.copy_(fb.unsqueeze(0).to(self.fb.dtype))
        self._rebuild_basis(window)


def _build_mel_frontend(model_dir: str) -> ParakeetTDTMelFrontend:
    from .assets import load_state_dict, split_state_dict

    groups = split_state_dict(load_state_dict(model_dir))
    mel = ParakeetTDTMelFrontend()
    mel.load_checkpoint_buffers(fb=groups["mel"]["fb"][0], window=groups["mel"]["window"])
    return mel.eval()


def _export_onnx(
    model: torch.nn.Module,
    waveform: torch.Tensor,
    output_path: Path,
    *,
    min_samples: int,
    max_samples: int,
) -> Path:
    from torch.export import Dim

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (waveform,),
            str(output_path),
            export_params=True,
            opset_version=OPSET_VERSION,
            do_constant_folding=True,
            input_names=[INPUT_NAME],
            output_names=OUTPUT_NAMES,
            dynamo=True,
            # The graph is ~50 kB, so keep it self-contained instead of emitting a
            # sidecar .data file that the packaging step would have to track.
            external_data=False,
            dynamic_shapes={INPUT_NAME: {1: Dim("time", min=min_samples, max=max_samples)}},
        )
    return output_path


def export_component(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    sample_rate: int = 16000,
    min_samples: int = MIN_SAMPLES,
    max_samples: int = MAX_SAMPLES,
) -> str:
    """Export the frontend and return the ONNX path (a single file, no buckets)."""
    if sample_rate != 16000:
        raise ValueError(f"parakeet-tdt expects 16 kHz audio, got {sample_rate}")

    model = _build_mel_frontend(model_dir)
    # The traced input only fixes the rank and dtype; the time axis is symbolic.
    waveform = torch.zeros(1, max_samples // 8, dtype=torch.float32)
    path = _export_onnx(
        model,
        waveform,
        Path(os.path.abspath(output_dir)) / "onnx" / f"{model_name}_mel_cpu.onnx",
        min_samples=min_samples,
        max_samples=max_samples,
    )
    print(f"exported mel frontend -> {path} (opset {OPSET_VERSION}, dynamic time axis, {N_MELS} mels)")
    return str(path)  # absolute: the pipeline resolves relative artifact paths against the package dir


def get_expected_mel_onnx(*, model_name: str, output_dir: str, **_kwargs) -> str:
    return os.path.join(os.path.abspath(output_dir), "onnx", f"{model_name}_mel_cpu.onnx")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="directory holding the .nemo archive")
    parser.add_argument("--model-name", default="parakeet-tdt-0.6b-v3")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args(argv)
    export_component(
        model_dir=args.model_dir,
        model_name=args.model_name,
        output_dir=args.output_dir,
        sample_rate=args.sample_rate,
    )


if __name__ == "__main__":
    main()
