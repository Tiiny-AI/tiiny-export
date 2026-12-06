"""Component-local Craft graph builder for SenseNova."""

from __future__ import annotations

from tiiny_export.exporters.common.craft.graph import ComponentGraph
from tiiny_export.exporters.common.craft.graph import GraphBuilder as _BaseGraphBuilder


class GraphBuilder(_BaseGraphBuilder):
    def __init__(self, bits: int) -> None:
        super().__init__(
            bits,
            layer_input_format="model_layers_{global_layer}_self_attn_{field_initial}cache_input",
        )


__all__ = ["ComponentGraph", "GraphBuilder"]
