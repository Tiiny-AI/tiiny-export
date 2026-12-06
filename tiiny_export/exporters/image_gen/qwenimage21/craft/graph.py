"""Component-local Craft graph builder for Qwen-Image 2.1."""

from __future__ import annotations

import tiiny_ir as tir

from tiiny_export.exporters.common.craft.graph import ComponentGraph
from tiiny_export.exporters.common.craft.graph import GraphBuilder as _BaseGraphBuilder


class GraphBuilder(_BaseGraphBuilder):
    def _port_naming(
        self,
        component: str,
        inputs: dict[str, tir.TensorSpec],
        outputs: dict[str, tir.TensorSpec],
        *,
        layer_input_format: str | None = None,
    ) -> tir.PortNaming:
        has_cache = component == "text_encoder" or component.startswith("transformer_")
        fmt = (
            layer_input_format
            if layer_input_format is not None
            else ("model_layers_{global_layer}_self_attn_{field_initial}cache_input" if has_cache else None)
        )
        return tir.PortNaming(
            inputs=tuple(inputs),
            outputs=tuple(outputs),
            layer_input_format=fmt,
            scratch="sdk_scratch",
        )


__all__ = ["ComponentGraph", "GraphBuilder"]
