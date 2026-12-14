"""Load the standard attention prefill/decode pair with one set of KV buffers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from tiiny_example.common.runtime.craft import CraftSession
from tiiny_example.common.runtime.resources import SessionOwner


def load_attention_pair(
    owner: SessionOwner, root: Path, config: Mapping[str, Any]
) -> tuple[CraftSession, CraftSession]:
    prefill = owner.open_session(root / config["prefill_path"], ports_path=root / config["prefill_ports_path"])
    decode = owner.open_session(
        root / config["decode_path"], ports_path=root / config["decode_ports_path"], dummy_all_caches=True
    )
    prefill.bind_shared_caches(decode)
    return prefill, decode
