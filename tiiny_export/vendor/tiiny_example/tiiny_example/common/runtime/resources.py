"""Lifetime of resident sessions. A caller-supplied manager remains caller-owned."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Self

from .craft import load_session
from .session import HmSession


class Closeable:
    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class SessionOwner(Closeable):
    @contextmanager
    def loading_sessions(self, weight_manager: Any | None) -> Iterator[None]:
        with ExitStack() as stack:
            if weight_manager is None:
                import tiiny_runtime

                weight_manager = tiiny_runtime.WeightManager(0)
                stack.callback(weight_manager.close)
            self.weight_manager = weight_manager
            self._sessions = stack
            yield
            self._sessions = stack.pop_all()

    def open_session(
        self,
        path: str | Path,
        *,
        ports_path: str | Path | None = None,
        dummy_inputs: Sequence[str] = (),
        dummy_all_caches: bool = False,
    ) -> HmSession:
        session = load_session(
            path,
            self.weight_manager,
            ports_path=ports_path,
            dummy_inputs=dummy_inputs,
            dummy_all_caches=dummy_all_caches,
        )
        return self._sessions.enter_context(session)

    def close(self) -> None:
        self._sessions.close()
