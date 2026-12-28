"""Qwen4-MoE on-device Tiiny runtime (Hyper-Connections + mmap Q4_0 PLE + VLM)."""

from .ple import MmapQ4PLELookup


__all__ = ["MmapQ4PLELookup"]
