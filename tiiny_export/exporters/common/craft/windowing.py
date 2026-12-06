"""SDK-free windowing helpers for Craft transformer sequences.

Keep this module free of ``tiiny_ir`` / ``mlir_hmcc`` imports so specs, config
builders, and tests can inspect windowing policies without loading the compiler
toolchain.
"""

from __future__ import annotations

from typing import Literal


BackendKind = Literal["cpp-v2", "binary"]


def decompose_static_windows(
    length: int,
    main_tile: int,
    tail_sizes: tuple[int, ...] = (512, 256, 64),
) -> tuple[int, ...]:
    """Decompose ``length`` into reusable staircase windows plus any exact tail without padding."""
    if type(length) is not int or length <= 0:
        raise ValueError("sequence length must be a positive integer")
    if type(main_tile) is not int or main_tile <= 0:
        raise ValueError("main_tile must be a positive integer")
    candidates = tuple(
        dict.fromkeys(size for size in (main_tile, *tail_sizes) if type(size) is int and 0 < size <= main_tile)
    )
    windows: list[int] = []
    remaining = length
    while remaining > 0:
        step = next((size for size in candidates if size <= remaining), remaining)
        windows.append(step)
        remaining -= step
    return tuple(windows)
