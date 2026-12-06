"""Keep the existing Qwen-Image runtime config and cross-graph cache ABI."""

import tiiny_ir as tir


def validate_cache_layouts(compiled):
    """Shared cache aliases must also denote identical physical device buffers."""
    tir.check_port_layout_compatible(compiled, predicate=lambda port: "cache_input" in port["name"])
