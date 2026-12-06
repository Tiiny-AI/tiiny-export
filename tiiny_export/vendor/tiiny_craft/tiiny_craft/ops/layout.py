"""Constraints on an intermediate tensor's compiler layout."""

from ..backends.mlir import layout as _mlir
from ..runtime.dispatch import operation
from ..types import Tensor


@operation(_mlir.preserve_layout)
def _preserve_layout(x: Tensor, *, layout: str | None) -> Tensor: ...


def preserve_layout(x: Tensor, *, layout: str | None = None) -> Tensor:
    """Keep permutes from crossing this edge; optionally fix its physical layout.

    With ``layout=None``, HMCC chooses the same physical layout for both sides
    of the marker. The logical shape and values are unchanged. Torch treats
    this constraint as an identity, preserving its input's device and dtype.
    """
    if layout is not None:
        if not isinstance(layout, str):
            raise TypeError("layout must be a layout name or None")
        if not layout or any(character.isspace() for character in layout):
            raise ValueError("layout must be a single nonempty layout name; use None for automatic selection")
    return _preserve_layout(x, layout=layout)
