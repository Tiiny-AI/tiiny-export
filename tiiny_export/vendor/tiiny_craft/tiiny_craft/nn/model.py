"""Compatibility name for parameter-owning modules with explicit block adapters."""

from .module import Module


class Model(Module):
    """Module retains the existing Model parameter and as_block interfaces."""
