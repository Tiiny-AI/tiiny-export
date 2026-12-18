"""Lightweight WAV I/O, resampling, and spectral feature frontends for ASR demos."""

from __future__ import annotations

import math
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


def load_wav(path: str | Path, *, target_sample_rate: int | None = 16000) -> tuple[torch.Tensor, int]:
    """Load a PCM WAV file as a 1-D mono float32 tensor in ``[-1, 1]``."""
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


def _hz_to_mel_slaney(freq: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    safe_freq = np.maximum(freq, min_log_hz)
    return np.where(freq >= min_log_hz, min_log_mel + np.log(safe_freq / min_log_hz) / logstep, freq / f_sp)


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), f_sp * mels)


def slaney_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    num_mel_bins: int = 80,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    """Construct Whisper/Slaney area-normalized mel filterbank ``(num_mel_bins, n_fft // 2 + 1)``."""
    max_freq = float(sample_rate / 2 if fmax is None else fmax)
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min = _hz_to_mel_slaney(np.asarray(fmin, dtype=np.float64))
    mel_max = _hz_to_mel_slaney(np.asarray(max_freq, dtype=np.float64))
    mel_pts = np.linspace(mel_min, mel_max, num_mel_bins + 2)
    filter_freqs = _mel_to_hz_slaney(mel_pts)

    f_diff = filter_freqs[1:] - filter_freqs[:-1]
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    weights = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (filter_freqs[2 : num_mel_bins + 2] - filter_freqs[:num_mel_bins])
    weights *= np.expand_dims(enorm, 0)
    return torch.from_numpy(weights.T.astype(np.float32))


def extract_whisper_features(
    waveform: torch.Tensor,
    *,
    sample_rate: int = 16000,
    num_mel_bins: int = 80,
    n_fft: int = 400,
    hop_length: int = 160,
    chunk_samples: int | None = None,
) -> torch.Tensor:
    """Compute Whisper/Qwen3 log10-mel spectrogram of shape ``(num_mel_bins, frames)``."""
    audio = waveform.float().reshape(-1)
    if chunk_samples is not None:
        if audio.numel() > chunk_samples:
            audio = audio[:chunk_samples]
        elif audio.numel() < chunk_samples:
            audio = F.pad(audio, (0, chunk_samples - audio.numel()))
    elif audio.numel() < n_fft:
        audio = F.pad(audio, (0, n_fft - audio.numel()))

    window = torch.hann_window(n_fft, dtype=torch.float32)
    stft = torch.stft(audio, n_fft=n_fft, hop_length=hop_length, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs().square()
    mel_filters = slaney_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, num_mel_bins=num_mel_bins)
    mel_spec = mel_filters @ magnitudes
    log_spec = torch.log10(torch.clamp(mel_spec, min=1e-10))
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    return (log_spec + 4.0) / 4.0


def _kaldi_mel_filterbank(sample_rate: int, fft_size: int, mel_bins: int) -> torch.Tensor:
    freq_bins = fft_size // 2 + 1
    min_mel = 1127.0 * math.log1p(20.0 / 700.0)
    max_mel = 1127.0 * math.log1p((sample_rate / 2.0) / 700.0)
    mel_pts = np.linspace(min_mel, max_mel, mel_bins + 2, dtype=np.float64)
    hz_pts = 700.0 * (np.exp(mel_pts / 1127.0) - 1.0)
    bins = np.clip(np.floor((fft_size + 1.0) * hz_pts / float(sample_rate)).astype(np.int64), 0, freq_bins - 1)

    filters = np.zeros((mel_bins, freq_bins), dtype=np.float32)
    for mel in range(mel_bins):
        left = int(bins[mel])
        center = max(left + 1, int(bins[mel + 1]))
        right = max(center + 1, int(bins[mel + 2]))
        for b in range(left, min(center, freq_bins)):
            filters[mel, b] = float(b - left) / float(center - left)
        for b in range(center, min(right, freq_bins)):
            filters[mel, b] = float(right - b) / float(right - center)
    return torch.from_numpy(filters)


def extract_fbank_features(
    waveform: torch.Tensor,
    *,
    sample_rate: int = 16000,
    mel_bins: int = 80,
    frame_length_ms: int = 25,
    frame_shift_ms: int = 10,
) -> torch.Tensor:
    """Compute Kaldi-style log-mel filterbank frames ``(frames, mel_bins)`` for FunASR."""
    audio = waveform.float().reshape(-1)
    if audio.numel() == 0:
        raise ValueError("Audio waveform is empty")
    frame_shift = sample_rate * frame_shift_ms // 1000
    frame_length = min(sample_rate * frame_length_ms // 1000, int(audio.numel()))
    frame_count = 1 + (int(audio.numel()) - frame_length) // frame_shift
    fft_size = 1 << (frame_length - 1).bit_length()

    scaled = audio * 32768.0
    frames = scaled.unfold(0, frame_length, frame_shift)[:frame_count]
    frames = frames - frames.mean(dim=-1, keepdim=True)
    prev = torch.cat([torch.zeros((frame_count, 1), dtype=torch.float32), frames[:, :-1]], dim=1)
    emphasized = frames - 0.97 * prev

    idx = torch.arange(frame_length, dtype=torch.float32)
    window = torch.ones(1, dtype=torch.float32) if frame_length == 1 else (
        0.54 - 0.46 * torch.cos(2.0 * math.pi * idx / float(frame_length - 1))
    )
    windowed = emphasized * window.unsqueeze(0)
    power = torch.fft.rfft(windowed, n=fft_size).abs().square()
    filters = _kaldi_mel_filterbank(sample_rate, fft_size, mel_bins)
    energy = torch.clamp(power @ filters.T, min=float(np.finfo(np.float32).eps))
    return torch.log(energy)


def apply_lfr(fbank: torch.Tensor, *, lfr_m: int = 7, lfr_n: int = 6) -> torch.Tensor:
    """Stack and subsample Kaldi FBank frames ``(T, D)`` into ``(T_lfr, lfr_m * D)``."""
    frames = int(fbank.shape[0])
    left_pad = (lfr_m - 1) // 2
    out_frames = (frames + lfr_n - 1) // lfr_n
    indices = torch.arange(out_frames, dtype=torch.long).unsqueeze(1) * lfr_n
    offsets = torch.arange(lfr_m, dtype=torch.long).unsqueeze(0) - left_pad
    src = torch.clamp(indices + offsets, min=0, max=frames - 1)
    return fbank[src].reshape(out_frames, -1)


def extract_funasr_features(waveform: torch.Tensor, *, lfr_m: int = 7, lfr_n: int = 6) -> torch.Tensor:
    """Compute FunASR-Nano LFR-stacked 560-dim Kaldi FBank features ``(frames, 560)``."""
    return apply_lfr(extract_fbank_features(waveform), lfr_m=lfr_m, lfr_n=lfr_n)
