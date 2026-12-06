"""Loader for the prebuilt C++ / OpenMP SSFP linear quantizer extension."""

from __future__ import annotations

import ctypes
import os
import threading
from typing import Any

import numpy as np


_LOAD_LOCK = threading.Lock()
_LOADED_LIB: Any = None
_LOAD_ATTEMPTED: bool = False


def get_native_ssfp_lib() -> Any:
    """Return the prebuilt ctypes shared library, or ``None`` if unavailable/disabled."""
    global _LOADED_LIB, _LOAD_ATTEMPTED
    if os.environ.get("TIINY_CRAFT_DISABLE_NATIVE_QUANT", "").strip().lower() in {"1", "true", "yes"}:
        return None
    if _LOAD_ATTEMPTED:
        return _LOADED_LIB
    with _LOAD_LOCK:
        if _LOAD_ATTEMPTED:
            return _LOADED_LIB
        _LOAD_ATTEMPTED = True
        try:
            from . import _ssfp_native

            so_path = getattr(_ssfp_native, "__file__", None)
            if not so_path:
                return None
            lib = ctypes.CDLL(str(so_path))
            lib.ssfp_quantize_has_f16c.argtypes = []
            lib.ssfp_quantize_has_f16c.restype = ctypes.c_int
            for fn_name, ptr_type in (
                ("ssfp_quantize_linear_f32", ctypes.POINTER(ctypes.c_float)),
                ("ssfp_quantize_linear_f16", ctypes.POINTER(ctypes.c_uint16)),
                ("ssfp_quantize_linear_bf16", ctypes.POINTER(ctypes.c_uint16)),
                ("ssfp_quantize_linear_f32_as_f16", ctypes.POINTER(ctypes.c_float)),
                ("ssfp_quantize_linear_bf16_as_f16", ctypes.POINTER(ctypes.c_uint16)),
            ):
                fn = getattr(lib, fn_name)
                fn.argtypes = [
                    ptr_type,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int8),
                    ctypes.POINTER(ctypes.c_uint16),
                    ctypes.c_int,
                ]
                fn.restype = ctypes.c_int
            _LOADED_LIB = lib
        except (ImportError, OSError, AttributeError):
            _LOADED_LIB = None
        return _LOADED_LIB


def _check_rc(rc: int) -> None:
    if rc == 1:
        raise ValueError("SSFP linear weights must be finite")
    if rc == 2:
        raise ValueError("nonzero SSFP group scale must be positive and representable in FP16")
    if rc != 0:
        raise RuntimeError(f"native SSFP quantizer failed with code {rc}")


def _resolve_num_threads() -> int:
    omp_env = os.environ.get("OMP_NUM_THREADS", "").strip()
    return int(omp_env) if omp_env.isdigit() and int(omp_env) > 0 else 0


def quantize_ssfp_linear_native(
    weight: np.ndarray,
    *,
    bits: int,
    aligned_channels: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Run the fused C++ SSFP quantizer; return ``None`` if the native extension is unavailable."""
    lib = get_native_ssfp_lib()
    if lib is None:
        return None
    src = np.ascontiguousarray(weight)
    channels, inputs = src.shape
    groups = inputs // 64
    mantissa = np.empty((groups, 64, aligned_channels), dtype=np.int8)
    scale = np.empty((groups, 1, aligned_channels), dtype=np.float16)
    num_threads = _resolve_num_threads()

    m_ptr = mantissa.ctypes.data_as(ctypes.POINTER(ctypes.c_int8))
    s_ptr = scale.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
    if src.dtype == np.dtype("float32"):
        rc = lib.ssfp_quantize_linear_f32(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            channels,
            aligned_channels,
            inputs,
            bits,
            m_ptr,
            s_ptr,
            num_threads,
        )
    elif src.dtype == np.dtype("float16"):
        rc = lib.ssfp_quantize_linear_f16(
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            channels,
            aligned_channels,
            inputs,
            bits,
            m_ptr,
            s_ptr,
            num_threads,
        )
    else:
        return None

    _check_rc(rc)
    return mantissa, scale


def quantize_ssfp_linear_torch_native(
    weight: Any,
    *,
    bits: int,
    align_co: int = 32,
    source_dtype: str = "float16",
) -> tuple[np.ndarray, np.ndarray] | None:
    """Zero-copy C++ SSFP quantization directly from a CPU torch.Tensor (BF16/FP16/FP32).

    When ``source_dtype == "float16"``, BF16 and FP32 inputs are rounded to FP16 in
    registers (IEEE-754 RNE) before quantization, matching ``tensor.to(float16)``
    bit-for-bit without allocating any intermediate FP32 or FP16 array.
    """
    lib = get_native_ssfp_lib()
    if lib is None:
        return None
    if source_dtype not in ("float16", "float32"):
        return None
    if type(bits) is not int or bits not in (4, 5, 6, 7, 8):
        raise ValueError("SSFP linear weights require 4 through 8 bits")
    if type(align_co) is not int or align_co <= 0:
        raise ValueError("align_co must be a positive integer")
    if getattr(weight, "ndim", 0) != 2 or any(size <= 0 for size in weight.shape):
        raise ValueError("SSFP linear weights must have positive [Co,Ci] dimensions")
    channels, inputs = int(weight.shape[0]), int(weight.shape[1])
    if inputs % 64:
        raise ValueError("SSFP linear weights require Ci divisible by 64")
    if weight.device.type != "cpu":
        return None

    dtype_name = str(weight.dtype)
    if dtype_name == "torch.float16":
        fn = lib.ssfp_quantize_linear_f16
        ptr_type = ctypes.POINTER(ctypes.c_uint16)
    elif dtype_name == "torch.bfloat16":
        fn = lib.ssfp_quantize_linear_bf16_as_f16 if source_dtype == "float16" else lib.ssfp_quantize_linear_bf16
        ptr_type = ctypes.POINTER(ctypes.c_uint16)
    elif dtype_name == "torch.float32":
        fn = lib.ssfp_quantize_linear_f32_as_f16 if source_dtype == "float16" else lib.ssfp_quantize_linear_f32
        ptr_type = ctypes.POINTER(ctypes.c_float)
    else:
        return None

    src = weight.detach().contiguous()
    aligned_channels = (channels + align_co - 1) // align_co * align_co
    groups = inputs // 64
    mantissa = np.empty((groups, 64, aligned_channels), dtype=np.int8)
    scale = np.empty((groups, 1, aligned_channels), dtype=np.float16)
    num_threads = _resolve_num_threads()

    rc = fn(
        ctypes.cast(src.data_ptr(), ptr_type),
        channels,
        aligned_channels,
        inputs,
        bits,
        mantissa.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        scale.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        num_threads,
    )
    _check_rc(rc)
    return mantissa, scale
