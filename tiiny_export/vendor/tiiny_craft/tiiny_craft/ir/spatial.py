"""Compatibility imports for compiler spatial helpers."""

from ..backends.mlir.spatial import _insert_zeros, _pad, _slice


__all__ = ["_insert_zeros", "_pad", "_slice"]
