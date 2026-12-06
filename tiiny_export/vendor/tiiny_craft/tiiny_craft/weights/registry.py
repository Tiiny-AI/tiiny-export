"""Logical weight, quantized weight and derived-constant registration."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal, Mapping

import tiiny_ir as tir

from ..constants import DerivedConstant
from ..metadata import construction_key as _recipe_key
from ..parameter_binding import CheckpointBinding, OperandBinding
from .specs import Weight


@dataclass(frozen=True)
class QuantizationWeight:
    """One logical weight expanded into the common SSFP operand pair."""

    source: Weight
    bits: Literal[4, 5, 6, 7, 8]
    kind: Literal["linear", "conv2d", "conv_transpose2d", "experts"]
    mantissa: Weight
    scale: Weight
    experts: int | None = None

    def __post_init__(self) -> None:
        if type(self.bits) is not int or self.bits not in (4, 5, 6, 7, 8):
            raise ValueError("QuantizationWeight bits must be an integer from 4 through 8")
        if self.kind not in ("linear", "conv2d", "conv_transpose2d", "experts"):
            raise ValueError(f"unsupported quantization kind {self.kind!r}")
        if self.kind == "experts" and (self.experts is None or self.experts < 1):
            raise ValueError("expert quantization requires a positive expert count")

    @property
    def operands(self) -> tuple[Weight, Weight]:
        return self.mantissa, self.scale

    def to_manifest(self) -> dict[str, Any]:
        return {
            "source": self.source.name,
            "logical": self.source.logical,
            "checkpoint_binding": (
                self.source.checkpoint_binding.to_manifest() if self.source.checkpoint_binding is not None else None
            ),
            "bits": self.bits,
            "kind": self.kind,
            "experts": self.experts,
            "operands": {
                "mantissa": {
                    "key": self.mantissa.logical or self.mantissa.name,
                    "shape": list(self.mantissa.shape),
                    "dtype": self.mantissa.dtype,
                },
                "scale": {
                    "key": self.scale.logical or self.scale.name,
                    "shape": list(self.scale.shape),
                    "dtype": self.scale.dtype,
                },
            },
        }


@dataclass(frozen=True)
class SEFPWeight:
    """One matmul right-hand weight expanded into shared-exponent operands."""

    source: Weight
    bits: Literal[8]
    kind: Literal["matmul_rhs", "linear_rhs"]
    mantissa: Weight
    exponent: Weight

    def __post_init__(self) -> None:
        if self.bits != 8:
            raise ValueError("SEFPWeight currently supports 8 bits")
        if self.kind not in ("matmul_rhs", "linear_rhs"):
            raise ValueError(f"unsupported SEFP kind {self.kind!r}")

    @property
    def operands(self) -> tuple[Weight, Weight]:
        return self.mantissa, self.exponent

    def to_manifest(self) -> dict[str, Any]:
        return {
            "source": self.source.name,
            "logical": self.source.logical,
            "bits": self.bits,
            "kind": self.kind,
            "operands": {
                "mantissa": {
                    "key": self.mantissa.logical or self.mantissa.name,
                    "shape": list(self.mantissa.shape),
                    "dtype": self.mantissa.dtype,
                },
                "exponent": {
                    "key": self.exponent.logical or self.exponent.name,
                    "shape": list(self.exponent.shape),
                    "dtype": self.exponent.dtype,
                },
            },
        }


@dataclass(frozen=True)
class _PendingSEFP:
    logical: str
    source: str
    bits: int
    kind: str
    source_shape: tuple[int, ...]


@dataclass(frozen=True)
class _PendingQuantized:
    logical: str
    source: str
    bits: int
    kind: str
    experts: int | None
    source_shape: tuple[int, ...] | None
    kernel_size: tuple[int, int] | None
    groups: int


class BindingRegistry:
    """Register logical weights, quantized weights and derived constants."""

    def __init__(self) -> None:
        self._entries: list[
            Weight | QuantizationWeight | SEFPWeight | DerivedConstant | _PendingQuantized | _PendingSEFP
        ] = []
        self._specs: dict[str, tir.TensorSpec] | None = None
        self.parameter_bindings: dict[str, CheckpointBinding] = {}
        self.operand_bindings: dict[str, OperandBinding] = {}

    def register_bound_parameter(self, operands: Mapping[str, OperandBinding]) -> None:
        """Register explicit identities and transformations; operand keys are backend decisions."""
        if not operands:
            raise ValueError("a logical parameter requires at least one operand binding")
        first = next(iter(operands.values()))
        if any(
            (item.parameter, item.parameter_spec, item.checkpoint, item.representation, item.bits)
            != (first.parameter, first.parameter_spec, first.checkpoint, first.representation, first.bits)
            for item in operands.values()
        ):
            raise ValueError("one operand group must refer to one logical parameter and construction plan")
        if first.parameter in self.parameter_bindings:
            if self.parameter_bindings[first.parameter] != first.checkpoint:
                raise ValueError(f"{first.parameter}: conflicting checkpoint construction plans")
            if all(self.operand_bindings.get(key) == value for key, value in operands.items()):
                return
            raise ValueError(f"{first.parameter}: conflicting backend operand generation rules")
        if set(operands) & self.operand_bindings.keys():
            raise ValueError("backend operand keys must be unique across logical parameters")
        source = Weight(
            first.parameter,
            first.parameter_spec.shape,
            first.parameter_spec.dtype,
            first.parameter,
            checkpoint_binding=first.checkpoint,
        )
        if first.representation == "identity":
            if len(operands) != 1:
                raise ValueError("identity lowering requires exactly one operand")
            key = next(iter(operands))
            entry = Weight(
                first.parameter, first.spec.shape, first.spec.dtype, key, checkpoint_binding=first.checkpoint
            )
        else:
            kinds = {"ssfp_linear": "linear", "ssfp_experts": "experts", "ssfp_conv2d": "conv2d"}
            parts = {item.part: (key, item) for key, item in operands.items()}
            if len(operands) != 2 or set(parts) != {"mantissa", "scale"}:
                raise ValueError("SSFP lowering requires explicit mantissa and scale operand bindings")
            mantissa_key, mantissa = parts["mantissa"]
            scale_key, scale = parts["scale"]
            kind = kinds[first.representation]
            entry = QuantizationWeight(
                source,
                first.bits,
                kind,
                Weight(mantissa_key, mantissa.spec.shape, mantissa.spec.dtype, mantissa_key, True),
                Weight(scale_key, scale.spec.shape, scale.spec.dtype, scale_key),
                source.shape[0] if kind == "experts" else None,
            )
        self.parameter_bindings[first.parameter] = first.checkpoint
        self.operand_bindings.update(operands)
        self._entries.append(entry)

    def register_weight(self, logical: str, checkpoint: str | None = None) -> None:
        weight = Weight(logical, (1,), "float16", logical)
        if checkpoint is not None:
            weight = Weight(checkpoint, (1,), "float16", logical)
        self._entries.append(weight)

    def register_quantized(
        self,
        logical: str,
        *,
        source: str | None = None,
        bits: Literal[4, 5, 6, 7, 8] = 4,
        kind: Literal["linear", "conv2d", "conv_transpose2d", "experts"] = "linear",
        experts: int | None = None,
        source_shape: tuple[int, ...] | None = None,
        kernel_size: tuple[int, int] | None = None,
        groups: int = 1,
    ) -> None:
        if not logical or logical.endswith((".weight", ".mantissa", ".scale")):
            raise ValueError("quantized logical name must be the projection prefix, not an operand")
        if type(groups) is not int or groups < 1:
            raise ValueError("quantized groups must be a positive integer")
        if kernel_size is not None:
            if len(kernel_size) != 2 or any(type(size) is not int or size < 1 for size in kernel_size):
                raise ValueError("Conv2d kernel_size must contain two positive integers")
            kernel_size = (kernel_size[0], kernel_size[1])
        self._entries.append(
            _PendingQuantized(
                logical, source or logical + ".weight", bits, kind, experts, source_shape, kernel_size, groups
            )
        )

    def register_sefp(
        self,
        logical: str,
        *,
        source: str | None = None,
        source_shape: tuple[int, ...],
        bits: Literal[8] = 8,
        kind: Literal["matmul_rhs", "linear_rhs"] = "matmul_rhs",
    ) -> None:
        if not logical or logical.endswith((".weight", ".mantissa", ".scale", ".exponent")):
            raise ValueError("SEFP logical name must be the weight prefix, not an operand")
        if len(source_shape) != 2 or any(type(size) is not int or size < 1 for size in source_shape):
            raise ValueError("SEFP source_shape must contain two positive dimensions")
        if bits != 8:
            raise ValueError("SEFPWeight currently supports 8 bits")
        self._entries.append(_PendingSEFP(logical, source or logical + ".weight", bits, kind, tuple(source_shape)))

    def register_constant(self, name: str, *, shape: tuple[int, ...], dtype: str, builder: Any) -> DerivedConstant:
        constant = DerivedConstant(name, tuple(shape), dtype, builder)
        self._entries.append(constant)
        return constant

    def bind(self, specs: Mapping[str, tir.TensorSpec]) -> BindingRegistry:
        if self._specs is not None:
            raise RuntimeError("BindingRegistry is already bound")
        self._specs = dict(specs)
        entries: list[Weight | QuantizationWeight | SEFPWeight | DerivedConstant] = []
        for entry in self._entries:
            if isinstance(entry, _PendingQuantized):
                entries.append(self._bind_quantized(entry))
            elif isinstance(entry, _PendingSEFP):
                entries.append(self._bind_sefp(entry))
            elif isinstance(entry, Weight):
                spec = self._specs.get(entry.logical or entry.name)
                if spec is None:
                    # placeholder shape from register_weight is replaced by the actual binding
                    raise KeyError(f"weight {entry.logical!r} has no captured binding")
                entries.append(
                    Weight(
                        entry.name,
                        tuple(spec.shape),
                        spec.dtype,
                        entry.logical,
                        checkpoint_binding=entry.checkpoint_binding,
                    )
                )
            else:
                entries.append(entry)
        declared: set[str] = set()
        for entry in entries:
            if isinstance(entry, QuantizationWeight):
                declared.update(
                    {
                        entry.mantissa.logical or entry.mantissa.name,
                        entry.scale.logical or entry.scale.name,
                    }
                )
            elif isinstance(entry, SEFPWeight):
                declared.update(
                    {
                        entry.mantissa.logical or entry.mantissa.name,
                        entry.exponent.logical or entry.exponent.name,
                    }
                )
            elif isinstance(entry, Weight):
                declared.add(entry.logical or entry.name)
        missing = sorted(set(self._specs) - declared)
        extra = sorted(declared - set(self._specs))
        if missing or extra:
            raise ValueError(f"registry/binding mismatch; unregistered={missing}, unknown={extra}")
        self._entries = entries
        return self

    def _bind_quantized(self, entry: _PendingQuantized) -> QuantizationWeight:
        assert self._specs is not None
        suffix = "_" if entry.kind == "experts" else "."
        mantissa_key = f"{entry.logical}{suffix}mantissa"
        scale_key = f"{entry.logical}{suffix}scale"
        mantissa = self._specs.get(mantissa_key)
        scale = self._specs.get(scale_key)
        if mantissa is None or scale is None:
            raise KeyError(f"quantized weight {entry.logical!r} is missing {mantissa_key!r} or {scale_key!r}")
        if entry.source_shape is None:
            if entry.kind == "linear":
                source_shape = (mantissa.shape[2], mantissa.shape[0] * 64)
            elif entry.kind == "experts":
                assert entry.experts is not None
                source_shape = (entry.experts, mantissa.shape[3], mantissa.shape[1] * 64)
            elif entry.kind == "conv2d":
                if entry.kernel_size is None:
                    raise ValueError("conv2d quantization requires kernel_size")
                kh, kw = entry.kernel_size
                blocks = mantissa.shape[0]
                if blocks * 64 % (kh * kw):
                    raise ValueError("conv2d mantissa blocks do not match kernel_size")
                source_shape = (mantissa.shape[2], blocks * 64 // (kh * kw), kh, kw)
            elif entry.kind == "conv_transpose2d":
                raise NotImplementedError("SSFP ConvTranspose2d lowering is not available")
            else:
                raise ValueError(f"kind {entry.kind!r} requires source_shape")
        else:
            source_shape = entry.source_shape
        return QuantizationWeight(
            source=Weight(entry.source, source_shape, "float16", entry.logical),
            bits=entry.bits,
            kind=entry.kind,
            mantissa=Weight(mantissa_key, mantissa.shape, mantissa.dtype, mantissa_key, True),
            scale=Weight(scale_key, scale.shape, scale.dtype, scale_key, False),
            experts=entry.experts,
        )

    def _bind_sefp(self, entry: _PendingSEFP) -> SEFPWeight:
        assert self._specs is not None
        mantissa_key = entry.logical + ".mantissa"
        exponent_key = entry.logical + ".exponent"
        mantissa = self._specs.get(mantissa_key)
        exponent = self._specs.get(exponent_key)
        if mantissa is None or exponent is None:
            raise KeyError(f"SEFP weight {entry.logical!r} is missing {mantissa_key!r} or {exponent_key!r}")
        rows, cols = entry.source_shape
        if entry.kind == "matmul_rhs":
            groups = (rows + 63) // 64
            expected_mantissa = (groups, 64, cols)
            expected_exponent = (groups, 1, cols)
        else:
            groups = (cols + 63) // 64
            expected_mantissa = (groups, 64, rows)
            expected_exponent = (groups, 1, rows)
        if mantissa.shape != expected_mantissa or exponent.shape != expected_exponent:
            raise ValueError(
                f"SEFP weight {entry.logical!r}: expected {expected_mantissa}/{expected_exponent}, "
                f"got {mantissa.shape}/{exponent.shape}"
            )
        return SEFPWeight(
            source=Weight(entry.source, entry.source_shape, "float16", entry.logical),
            bits=8,
            kind=entry.kind,
            mantissa=Weight(mantissa_key, mantissa.shape, mantissa.dtype, mantissa_key, True),
            exponent=Weight(exponent_key, exponent.shape, exponent.dtype, exponent_key, True),
        )

    def catalog(self) -> tuple[Weight | QuantizationWeight | SEFPWeight | DerivedConstant, ...]:
        if self._specs is None:
            raise RuntimeError("BindingRegistry.bind(specs) is required before catalog()")
        return tuple(self._entries)  # type: ignore[return-value]

    @classmethod
    def from_program(cls, program: tir.Program, *, constants: Iterable[DerivedConstant] = ()) -> BindingRegistry:
        """Collect explicit parameter provenance already attached to SDK invocation rows."""
        result = cls()
        specs = {}
        for stage in (program, *program.following):
            if stage.constants is None:
                continue
            for row in stage.constants.rows:
                parameters = {}
                for binding in row:
                    if binding.recipe is None:
                        raise ValueError(f"{binding.key}: no explicit OperandBinding")
                    operand = OperandBinding.from_recipe(binding.recipe)
                    parameters.setdefault(operand.parameter, {})[binding.key] = operand
                    previous = specs.get(binding.key)
                    if previous is not None and previous != binding.spec:
                        raise ValueError(f"{binding.key}: conflicting operand specifications")
                    specs[binding.key] = binding.spec
                for operands in parameters.values():
                    result.register_bound_parameter(operands)
        for constant in constants:
            result.register_constant(
                constant.name, shape=constant.shape, dtype=constant.dtype, builder=constant.builder
            )
        return result.bind(specs)

    @classmethod
    def merge(cls, registries: Iterable[BindingRegistry]) -> BindingRegistry:
        """Share native slots only after comparing their source and generation rules."""
        variants = tuple(registries)
        if not variants:
            raise ValueError("registry merging requires at least one variant")
        result = cls()
        result._specs = {}
        seen = {}
        for registry in variants:
            for logical, binding in registry.parameter_bindings.items():
                if logical in result.parameter_bindings and result.parameter_bindings[logical] != binding:
                    raise ValueError(f"{logical}: incompatible checkpoint bindings across buckets")
                result.parameter_bindings[logical] = binding
            for key, binding in registry.operand_bindings.items():
                if key in result.operand_bindings and result.operand_bindings[key] != binding:
                    raise ValueError(f"{key}: incompatible operand bindings across buckets")
                result.operand_bindings[key] = binding
            for entry in registry.catalog():
                if isinstance(entry, DerivedConstant):
                    keys = (entry.name,)
                    rule = (DerivedConstant, entry.name, entry.shape, entry.dtype, _recipe_key(entry.builder))
                    operands = ()
                else:
                    operands = entry.operands if isinstance(entry, (QuantizationWeight, SEFPWeight)) else (entry,)
                    keys = tuple(operand.logical or operand.name for operand in operands)
                    rule = entry
                signature = keys, rule
                if any(key in seen and seen[key] != signature for key in keys):
                    raise ValueError(f"{keys}: incompatible native specifications or generation rules across buckets")
                if all(key in seen for key in keys):
                    continue
                result._entries.append(entry)
                seen.update(dict.fromkeys(keys, signature))
                for operand in operands:
                    result._specs[operand.logical or operand.name] = tir.TensorSpec(operand.shape, operand.dtype)
        return result
