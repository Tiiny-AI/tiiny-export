"""Single-device execution context; operators are implemented in backends."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, ExitStack
from contextvars import ContextVar
from dataclasses import fields, is_dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import tiiny_ir as tir
import torch

from .context import _session
from .materialize import Materializer
from .weights import WeightRef, WeightStore


if TYPE_CHECKING:
    from ..weights.specs import Weight

_checks: ContextVar[list[tuple[torch.Tensor, str]] | None] = ContextVar("tiiny_craft_checks", default=None)


class Session:
    """Run the original forwards on one CPU/CUDA device, without model-side placement.

    CUDA weights stay resident by default; CPU keeps the store's bounded cache.
    Move mutable state once with to_device and retain those returned buffers.
    Reference arithmetic is floating point; SSFP/SEFP/TE device equivalence is
    deliberately not implied. Compilation keeps the model's quantization policy.
    """

    def __init__(
        self,
        weights: WeightStore,
        *,
        backend: str = "torch",
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        weight_policy: str | None = None,
        weight_dtype: torch.dtype | None = None,
    ) -> None:
        if backend != "torch":
            raise ValueError("reference execution currently supports backend='torch'")
        from ..backends.torch import initialize

        initialize()
        self.weights = weights
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Torch reference execution supports CPU or a single CUDA device")
        if self.device.type == "cpu":
            self.device = torch.device("cpu")
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is not available")
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            if not 0 <= index < torch.cuda.device_count():
                raise ValueError("CUDA device index is out of range")
            self.device = torch.device("cuda", index)
        if dtype not in (None, torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError("session dtype must be a floating Torch dtype")
        self.dtype = dtype
        if weight_dtype not in (None, torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError("weight_dtype must be a floating Torch dtype")
        self.weight_dtype = weight_dtype
        policy = ("resident" if self.device.type == "cuda" else "bounded") if weight_policy is None else weight_policy
        if policy not in ("resident", "bounded"):
            raise ValueError("weight_policy must be 'resident' or 'bounded'")
        self.weight_policy = policy
        self.observer: Callable[[Callable, tuple, dict, object], None] | None = None
        self.materializer = Materializer(
            weights, device=self.device, dtype=self.dtype, resident=policy == "resident", weight_dtype=self.weight_dtype
        )

    def to_device(self, value: object) -> object:
        """Move an input/state tree once; retain returned state for subsequent calls."""
        if isinstance(value, np.ndarray):
            if not value.flags.c_contiguous or not value.flags.writeable:
                raise ValueError("NumPy execution buffers must be writable and contiguous")
            value = torch.from_numpy(value)
        if isinstance(value, torch.Tensor):
            dtype = self.dtype if value.is_floating_point() and self.dtype is not None else value.dtype
            return value.to(device=self.device, dtype=dtype)
        if is_dataclass(value) and not isinstance(value, type):
            return replace(value, **{field.name: self.to_device(getattr(value, field.name)) for field in fields(value)})
        if isinstance(value, Mapping):
            return {key: self.to_device(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return tuple(self.to_device(item) for item in value)
        return value

    def check(self, condition: torch.Tensor, message: str) -> None:
        """Check CUDA values together at the run boundary, without per-op host reads."""
        condition = condition.all()
        if condition.device.type == "cuda":
            checks = _checks.get()
            if checks is None:
                raise RuntimeError("CUDA value checks require an active Session.run")
            checks.append((condition, message))
        elif not bool(condition):
            raise ValueError(message)

    def acquire(
        self, reference: WeightRef | torch.Tensor | Weight, dtype: torch.dtype, *, logical: bool = False
    ) -> AbstractContextManager[torch.Tensor]:
        return self.materializer.acquire(reference, dtype, logical=logical)

    def run(
        self,
        program: object,
        hidden: torch.Tensor | np.ndarray,
        *args: object,
        stage_inputs: Mapping[int | str, tir.StageInputs] | None = None,
        data_inputs: tuple[object, ...] = (),
        **kwargs: object,
    ) -> torch.Tensor | np.ndarray | tuple | dict[str, torch.Tensor | np.ndarray]:
        from ..nn.module import Module
        from ..nn.program import ProgramDefinition, define

        def specs(value: object) -> object:
            if isinstance(value, (torch.Tensor, np.ndarray)):
                dtype = str(value.dtype).removeprefix("torch.")
                # The sequence ABI is FP16; reference execution can retain FP32 arithmetic.
                if dtype in ("float16", "float32", "float64", "bfloat16"):
                    dtype = "float16"
                return tir.TensorSpec(tuple(value.shape), dtype)
            if is_dataclass(value) and not isinstance(value, type):
                return replace(value, **{field.name: specs(getattr(value, field.name)) for field in fields(value)})
            if isinstance(value, (tuple, list)):
                return tuple(specs(item) for item in value)
            raise TypeError("model execution inputs must be tensors, state bundles or sequences of bundles")

        result_names: tuple[str, ...] = ()
        if isinstance(program, (Module, ProgramDefinition)):
            if stage_inputs is not None or data_inputs:
                raise TypeError("model/definition execution takes forward inputs instead of stage_inputs")
            if isinstance(program, Module):
                program = define(
                    program,
                    specs(hidden),
                    *(specs(value) for value in args),
                    **{name: specs(value) for name, value in kwargs.items()},
                )
            result_names = program._result_names
            hidden, data_inputs, stage_inputs = program.bind_execution_inputs(hidden, *args, **kwargs)
            program = program.program
        elif args or kwargs:
            raise TypeError("SDK Program execution takes stage_inputs; use a definition for forward inputs")

        signature = program.program if isinstance(program, tir.ExecutionPlan) else program
        if signature.dataflow is not None:

            def logical_calls(body):
                return tuple(
                    replace(op, calls=logical_calls(op.calls))
                    if isinstance(op, tir.FlowLoop)
                    else replace(op, input_layout=None, output_layout=None)
                    for op in body
                )

            # Torch tensors retain logical coordinates; physical layout hints affect compilation only.
            program = replace(
                signature, dataflow=replace(signature.dataflow, body=logical_calls(signature.dataflow.body))
            )

        def state_tensor(value: object) -> object:
            if isinstance(value, np.ndarray):
                if not value.flags.c_contiguous or not value.flags.writeable:
                    raise ValueError("NumPy execution buffers must be writable and contiguous")
                value = torch.from_numpy(value)
            if isinstance(value, torch.Tensor):
                dtype = self.dtype if value.is_floating_point() and self.dtype is not None else value.dtype
                if value.device != self.device or value.dtype != dtype:
                    raise ValueError("move layer state once with session.to_device(...) and retain returned buffers")
                return value
            if is_dataclass(value) and not isinstance(value, type):
                return replace(
                    value, **{field.name: state_tensor(getattr(value, field.name)) for field in fields(value)}
                )
            if isinstance(value, Mapping):
                return {key: state_tensor(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return tuple(state_tensor(item) for item in value)
            return value

        numpy_input = isinstance(hidden, np.ndarray)

        def numpy_result(
            value: torch.Tensor | tuple[torch.Tensor, ...] | dict[str, torch.Tensor],
        ) -> np.ndarray | tuple[np.ndarray, ...] | dict[str, np.ndarray]:
            if isinstance(value, Mapping):
                return {key: numpy_result(item) for key, item in value.items()}
            if isinstance(value, tuple):
                return tuple(numpy_result(item) for item in value)
            return (value.float() if value.dtype == torch.bfloat16 else value).numpy()

        if stage_inputs is not None and any(not isinstance(value, tir.StageInputs) for value in stage_inputs.values()):
            raise TypeError("execution inputs must be StageInputs")
        inputs = (
            {
                index: tir.StageInputs(state_tensor(value.layer_inputs), self.to_device(value.shared))
                for index, value in stage_inputs.items()
            }
            if stage_inputs is not None
            else None
        )
        token = _session.set(self)
        checks: list[tuple[torch.Tensor, str]] = []
        check_token = _checks.set(checks)
        try:
            with torch.inference_mode(), ExitStack() as constants:
                signature = program.program if isinstance(program, tir.ExecutionPlan) else program
                readonly = {binding.key for _, binding in getattr(signature.dataflow, "readonly", ())}
                shared_constants = {}
                hidden_tensor = self.to_device(hidden)

                def resolve(binding):
                    reference = self.weights.reference(binding)
                    if binding.key not in readonly:
                        return reference
                    if binding.key not in shared_constants:
                        shared_constants[binding.key] = constants.enter_context(
                            self.acquire(reference, self.dtype or hidden_tensor.dtype)
                        )
                    return shared_constants[binding.key]

                data_specs = (
                    tuple(port.spec for port in signature.dataflow.arguments[1:])
                    if signature.dataflow is not None
                    else signature.data_inputs or ()
                )
                data = (
                    self.to_device(data_inputs)
                    if len(data_specs) != len(data_inputs)
                    else tuple(
                        torch.as_tensor(value, device=self.device, dtype=torch.float32)
                        if spec.dtype == "float32"
                        else self.to_device(value)
                        for value, spec in zip(data_inputs, data_specs, strict=True)
                    )
                )
                result = tir.execute(
                    program,
                    hidden_tensor,
                    stage_inputs=inputs,
                    data_inputs=data,
                    resolve=resolve,
                )
                if checks:
                    # One small diagnostic transfer per call; no device-side assert
                    # that could destroy the CUDA context on invalid runtime lengths.
                    valid = torch.stack([value for value, _ in checks]).cpu().tolist()
                    for success, (_, message) in zip(valid, checks, strict=True):
                        if not success:
                            raise ValueError(message)
                if result_names:
                    values = result if isinstance(result, tuple) else (result,)
                    result = dict(zip(result_names, values, strict=True))
                if numpy_input and self.device.type == "cpu":
                    return numpy_result(result)
                return result
        finally:
            _checks.reset(check_token)
            _session.reset(token)
