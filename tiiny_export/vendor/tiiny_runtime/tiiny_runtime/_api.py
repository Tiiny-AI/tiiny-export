"""Direct XH2A NPU runtime Python adapter."""

from __future__ import annotations

from tiiny_runtime import _xh2_direct as _native


StatusError = _native.StatusError
DeviceMemoryError = _native.DeviceMemoryError
DeviceTimeoutError = _native.DeviceTimeoutError
DeviceLostError = _native.DeviceLostError
TensorInfo = _native.TensorInfo
DeviceBuffer = _native.DeviceBuffer
DeviceTensor = _native.DeviceTensor
WeightManager = _native.WeightManager
WeightPackage = _native.WeightPackage
Option = _native.Option
Model = _native.Model
load = _native.load
load_model_info = _native.load_model_info
is_device_present = _native.is_device_present

__all__ = [
    "DeviceBuffer",
    "DeviceLostError",
    "DeviceMemoryError",
    "DeviceTensor",
    "DeviceTimeoutError",
    "Model",
    "Option",
    "StatusError",
    "TensorInfo",
    "WeightManager",
    "WeightPackage",
    "is_device_present",
    "load",
    "load_model_info",
]
