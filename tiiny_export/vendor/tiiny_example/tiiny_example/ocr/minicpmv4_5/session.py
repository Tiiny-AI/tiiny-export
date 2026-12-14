"""Small named-input wrapper around the built-in direct XH2A runtime."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from tiiny_example.common.session import (  # noqa: F401
    CraftSession,
    HmSession,
    PortMap,
    install_weight_packages,
    load_session,
)


def new_weight_manager() -> Any:
    import tiiny_runtime

    return tiiny_runtime.WeightManager(0)


def load_hm_session(
    path: str,
    weight_manager: Any,
    *,
    dummy_inputs: Sequence[str] = (),
) -> HmSession:
    import tiiny_runtime

    option = tiiny_runtime.Option(weight_manager)
    if dummy_inputs:
        option.set_dummy_tensors(list(dummy_inputs))
    return HmSession(tiiny_runtime.load(path, option=option))
