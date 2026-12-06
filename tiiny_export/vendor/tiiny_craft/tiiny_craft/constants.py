"""Literal and derived constant declarations, independent of execution and lowering."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

import numpy as np
import tiiny_ir as tir
from mlir_hmcc import ir
from numpy.typing import NDArray


if TYPE_CHECKING:
    from .runtime.weights import WeightRef
    from .weights.specs import Weight

ConstantValue = Union[NDArray[np.generic], ir.Value, "Weight", "WeightRef"]


@dataclass(frozen=True)
class Constant:
    """Zero-input constant builder; array contents are read at each invocation.

    Reuse the descriptor across IR contexts with arrays or Weight references.
    An ir.Value remains tied to its original context and SSA scope.
    """

    value: ConstantValue

    def __call__(self) -> ir.Value:
        from .ops.constant import constant

        return constant(self.value)


@dataclass(frozen=True)
class DerivedConstant:
    """A derived graph constant; the builder produces its payload offline."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    builder: Any

    def __post_init__(self) -> None:
        if not callable(getattr(self.builder, "build", None)):
            raise TypeError("constant builder must provide build()")
        if not self.shape or any(type(size) is not int or size <= 0 for size in self.shape):
            raise ValueError("constant shape must contain positive static dimensions")

    def build(self) -> Any:
        """Materialize the declared compiler storage dtype after building the logical value."""
        return self.build_logical().astype(self.dtype, copy=False)

    def build_logical(self) -> Any:
        """Keep floating builder precision until the selected backend materializes it."""
        value = self.builder.build()
        if getattr(value, "shape", None) != self.shape:
            raise ValueError(
                f"constant {self.name!r} builder produced {getattr(value, 'shape', None)}, expected {self.shape}"
            )
        actual = getattr(value, "dtype", None)
        expected = np.dtype(self.dtype)
        if actual != expected and not (getattr(actual, "kind", None) == expected.kind == "f"):
            raise ValueError(
                f"constant {self.name!r} builder produced {getattr(value, 'dtype', None)}, expected {self.dtype}"
            )
        return value

    def value(self) -> Any:
        """Resolve through the selected backend without eagerly building a payload."""
        from .ops.constant import derived_constant

        return derived_constant(self)

    def recipe(self) -> tir.WeightRecipe:
        """Capture or defer this module-local declaration without running its builder."""
        from .metadata import construction_key

        spec = tir.TensorSpec(self.shape, self.dtype)
        recipe = tir.WeightRecipe(
            self.name,
            spec,
            "derived_constant",
            (
                ("builder", f"{type(self.builder).__module__}.{type(self.builder).__qualname__}"),
                ("identity", repr(construction_key(self.builder))),
            ),
        )
        return recipe

    def to_manifest(self) -> dict[str, Any]:
        return {
            "key": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "kind": "constant",
            "recipe": type(self.builder).__name__,
        }
