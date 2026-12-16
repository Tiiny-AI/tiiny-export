"""Lightweight WAV I/O and resampling helpers using stdlib ``wave`` and PyTorch."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def resample_audio(waveform: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
    """Resample a 1-D mono float32 waveform using linear interpolation."""
    if src_sr == dst_sr or waveform.numel() == 0:
        return waveform.float()
    target_len = max(1, int(round(waveform.numel() * dst_sr / src_sr)))
    return F.interpolate(
        waveform.float().view(1, 1, -1),
        size=target_len,
        mode="linear",
        align_corners=False,
    ).view(-1)


def load_wav(path: str | Path, *, target_sample_rate: int | None = None) -> tuple[torch.Tensor, int]:
    """Load a WAV file as a 1-D mono float32 tensor in ``[-1, 1]``."""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width ({sampwidth} bytes) in {wav_path}")

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    tensor = torch.from_numpy(np.ascontiguousarray(audio))
    if target_sample_rate is not None and sample_rate != target_sample_rate:
        tensor = resample_audio(tensor, sample_rate, target_sample_rate)
        sample_rate = target_sample_rate
    return tensor, sample_rate


def save_wav(waveform: torch.Tensor | np.ndarray, path: str | Path, sample_rate: int) -> Path:
    """Save a 1-D mono waveform in ``[-1, 1]`` to a 16-bit PCM WAV file."""
    if isinstance(waveform, torch.Tensor):
        audio = waveform.detach().to(device="cpu", dtype=torch.float32).reshape(-1).numpy()
    else:
        audio = np.asarray(waveform, dtype=np.float32).reshape(-1)
    audio = np.clip(audio, -1.0, 1.0)
    pcm = np.round(audio * 32767.0).astype(np.int16)

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(output), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return output
