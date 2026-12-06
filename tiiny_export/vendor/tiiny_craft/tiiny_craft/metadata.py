"""Stable identities for declared construction plans and static configuration."""

import hashlib
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any

import numpy as np


def construction_key(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return type(value), value
    if isinstance(value, np.ndarray):
        return np.ndarray, value.shape, value.dtype.str, hashlib.sha256(value.tobytes()).digest()
    if isinstance(value, (tuple, list)):
        return type(value), tuple(construction_key(item) for item in value)
    if isinstance(value, Mapping):
        return type(value), frozenset((construction_key(key), construction_key(item)) for key, item in value.items())
    if callable(getattr(value, "binding_key", None)):
        return type(value), construction_key(value.binding_key())
    if is_dataclass(value) and not isinstance(value, type):
        return type(value), tuple((item.name, construction_key(getattr(value, item.name))) for item in fields(value))
    return type(value), id(value)
