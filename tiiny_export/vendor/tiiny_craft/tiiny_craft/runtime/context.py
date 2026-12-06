"""Scoped reference execution, independent of operator implementations."""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .session import Session


_session: ContextVar[Session | None] = ContextVar("tiiny_craft_session", default=None)


def current_session() -> Session | None:
    return _session.get()
