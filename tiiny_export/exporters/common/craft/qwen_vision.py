"""Shared dynamic single-bucket Craft ViT builder for Qwen3-VL / Qwen3.5 vision families."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    full,
    gelu,
    greater,
    mul,
    nn,
    reduce_sum,
    reshape,
    transpose,
    where,
)
from tiiny_export.exporters.common.craft.artifacts import LookupAsset
from tiiny_export.exporters.common.craft.attention import (
    StaticAttentionStage,
    pack_kv_if_hmfp8,
    qkv_workspace_specs,
)
from tiiny_export.exporters.common.craft.dynamic import preferred_static_attention_config
from tiiny_export.exporters.common.craft.graph import ComponentGraph, GraphBuilder
from tiiny_export.exporters.common.craft.pipeline import (
    CraftExportPipeline,
    CraftGraphSpec,
    default_cpp_v2_build_options,
    format_graph_name,
)
from tiiny_export.exporters.common.craft.schedule import append_ping_pong_layers


def _make_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = True,
    bits: Literal[4, 8] | None = None,
) -> nn.Linear:
    if bits is None or in_features % 64 != 0 or out_features % 64 != 0:
        return nn.Linear(in_features, out_features, bias=bias, precision=None)
    return nn.Linear(in_features, out_features, bias=bias, bits=bits)


@dataclass(frozen=True)
class QwenDynamicVisionConfig:
    hidden_size: int
    intermediate_size: int
    num_heads: int
    depth: int
    in_channels: int = 3
    temporal_patch_size: int = 2
    patch_size: int = 16
    spatial_merge_size: int = 2
    num_position_embeddings: int = 2304
    out_hidden_size: int = 2560
    deepstack_visual_indexes: tuple[int, ...] = ()
    hidden_act: str = "gelu_pytorch_tanh"
    layer_norm_eps: float = 1e-6
    checkpoint_prefix: str = "model.visual"

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> QwenDynamicVisionConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        vision = raw.get("vision_config") or raw.get("visual_config")
        if not isinstance(vision, dict):
            raise ValueError(f"{model_dir}: missing vision_config in config.json")
        text = raw.get("text_config", {})
        out_hidden = vision.get("out_hidden_size") or text.get("hidden_size")
        if out_hidden is None:
            raise ValueError(f"{model_dir}: missing vision out_hidden_size")
        deepstack = tuple(int(v) for v in (vision.get("deepstack_visual_indexes") or ()))
        return cls(
            hidden_size=int(vision["hidden_size"]),
            intermediate_size=int(vision["intermediate_size"]),
            num_heads=int(vision["num_heads"]),
            depth=int(vision["depth"]),
            in_channels=int(vision.get("in_channels", 3)),
            temporal_patch_size=int(vision.get("temporal_patch_size", 2)),
            patch_size=int(vision["patch_size"]),
            spatial_merge_size=int(vision.get("spatial_merge_size", 2)),
            num_position_embeddings=int(vision["num_position_embeddings"]),
            out_hidden_size=int(out_hidden),
            deepstack_visual_indexes=deepstack,
            hidden_act=str(vision.get("hidden_act", "gelu_pytorch_tanh")),
            layer_norm_eps=float(vision.get("layer_norm_eps", 1e-6)),
        )

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_heads:
            raise ValueError("vision hidden_size must be divisible by num_heads")
        if self.source_head_dim % 2:
            raise ValueError("vision head_dim must be even for 2D RoPE")
        if list(self.deepstack_visual_indexes) != sorted(set(self.deepstack_visual_indexes)):
            raise ValueError("deepstack_visual_indexes must be strictly increasing")
        if any(not 0 <= index < self.depth for index in self.deepstack_visual_indexes):
            raise ValueError("deepstack index out of range")

    @property
    def source_head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def padded_head_dim(self) -> int:
        return ((self.source_head_dim + 63) // 64) * 64

    @property
    def patch_input_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size

    @property
    def merge_area(self) -> int:
        return self.spatial_merge_size * self.spatial_merge_size

    @property
    def merged_dim(self) -> int:
        return self.hidden_size * self.merge_area


class QwenVisionEntry(nn.Model):
    def __init__(self, config: QwenDynamicVisionConfig, patches: int, bits: int | None) -> None:
        self.patches = patches
        self.patch_embed = _make_linear(config.patch_input_dim, config.hidden_size, bias=True, bits=bits)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        prefix = config.checkpoint_prefix
        self.set_checkpoint_bindings(
            {
                "patch_embed.weight": CheckpointBinding(
                    f"{prefix}.patch_embed.proj.weight",
                    (TensorTransform("reshape", (config.hidden_size, config.patch_input_dim)),),
                    absolute=True,
                ),
                "patch_embed.bias": CheckpointBinding(f"{prefix}.patch_embed.proj.bias", absolute=True),
                "pos_embed.weight": CheckpointBinding(f"{prefix}.pos_embed.weight", absolute=True),
            }
        )

    def forward(self, pixels: Tensor, indices: Tensor, weights: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.patches, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        pixels = where(keep, pixels, zero)
        positions = reduce_sum(
            mul(self.pos_embed(reshape(indices, (self.patches, 4))), reshape(weights, (self.patches, 4, 1))),
            dim=1,
        )
        return where(keep, add(self.patch_embed(pixels), positions), zero)


class QwenVisionQKV(nn.Module):
    def __init__(self, config: QwenDynamicVisionConfig, patches: int, bits: int | None) -> None:
        self.patches = patches
        self.heads = config.num_heads
        self.head_dim = config.padded_head_dim
        source_head = config.source_head_dim
        half = source_head // 2
        pad_half = (self.head_dim - source_head) // 2
        inner = self.heads * self.head_dim
        source_inner = self.heads * source_head

        self.q_proj = _make_linear(config.hidden_size, inner, bias=True, bits=bits)
        self.k_proj = _make_linear(config.hidden_size, inner, bias=True, bits=bits)
        self.v_proj = _make_linear(config.hidden_size, inner, bias=True, bits=bits)

        bindings: dict[str, CheckpointBinding] = {}
        for part, name in enumerate(("q_proj", "k_proj", "v_proj")):
            w_transforms: list[TensorTransform] = [
                TensorTransform.narrow(axis=0, start=part * source_inner, length=source_inner),
            ]
            b_transforms: list[TensorTransform] = [
                TensorTransform.narrow(axis=0, start=part * source_inner, length=source_inner),
            ]
            if pad_half > 0:
                w_transforms.extend(
                    [
                        TensorTransform("reshape", (self.heads, 2, half, config.hidden_size)),
                        TensorTransform.pad(axis=2, before=0, after=pad_half),
                        TensorTransform("reshape", (inner, config.hidden_size)),
                    ]
                )
                b_transforms.extend(
                    [
                        TensorTransform("reshape", (self.heads, 2, half)),
                        TensorTransform.pad(axis=2, before=0, after=pad_half),
                        TensorTransform("reshape", (inner,)),
                    ]
                )
            bindings[f"{name}.weight"] = CheckpointBinding("qkv.weight", tuple(w_transforms))
            bindings[f"{name}.bias"] = CheckpointBinding("qkv.bias", tuple(b_transforms))
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, rope_cos: Tensor, rope_sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        query = reshape(self.q_proj(hidden), (1, self.patches, self.heads, self.head_dim))
        key = reshape(self.k_proj(hidden), (1, self.patches, self.heads, self.head_dim))
        value = transpose(reshape(self.v_proj(hidden), (1, self.patches, self.heads, self.head_dim)), (0, 2, 1, 3))
        query = transpose(RoPE()(query, rope_cos, rope_sin), (0, 2, 1, 3))
        key = transpose(RoPE()(key, rope_cos, rope_sin), (0, 2, 1, 3))
        return query, key, value


class QwenVisionProjection(nn.Model):
    def __init__(
        self,
        config: QwenDynamicVisionConfig,
        window: int,
        bits: int | None,
        kv_precision: str,
    ) -> None:
        self.window = window
        self.kv_precision = kv_precision
        self.scale = config.source_head_dim**-0.5
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = QwenVisionQKV(config, window, bits)

    def forward(self, hidden: Tensor, cosine: Tensor, sine: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        keep_4d = reshape(greater(valid, 0.0), (1, 1, self.window, 1))
        q, k, v = self.attn(self.norm1(hidden), transpose(cosine, (0, 2, 1, 3)), transpose(sine, (0, 2, 1, 3)))
        zero_4d = full((1, 1, 1, 1), 0.0, dtype="float16")
        k, v = pack_kv_if_hmfp8(where(keep_4d, k, zero_4d), where(keep_4d, v, zero_4d), kv_precision=self.kv_precision)
        return mul(q, self.scale), k, v


class QwenVisionPostAttention(nn.Model):
    def __init__(
        self,
        config: QwenDynamicVisionConfig,
        window: int,
        attention_bits: int | None,
        ffn_bits: int | None,
    ) -> None:
        self.window = window
        self.heads = config.num_heads
        self.head_dim = config.padded_head_dim
        self.inner = self.heads * self.head_dim
        self.approximate = config.hidden_act == "gelu_pytorch_tanh"

        self.proj = _make_linear(self.inner, config.hidden_size, bias=True, bits=attention_bits)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

        padded_inter = ((config.intermediate_size + 63) // 64) * 64
        self.linear_fc1 = _make_linear(config.hidden_size, padded_inter, bias=True, bits=ffn_bits)
        self.linear_fc2 = _make_linear(padded_inter, config.hidden_size, bias=True, bits=ffn_bits)

        bindings: dict[str, CheckpointBinding] = {}
        half = config.source_head_dim // 2
        pad_half = (self.head_dim - config.source_head_dim) // 2
        if pad_half > 0:
            bindings["proj.weight"] = CheckpointBinding(
                "attn.proj.weight",
                (
                    TensorTransform("reshape", (config.hidden_size, self.heads, 2, half)),
                    TensorTransform.pad(axis=3, before=0, after=pad_half),
                    TensorTransform("reshape", (config.hidden_size, self.inner)),
                ),
            )
        else:
            bindings["proj.weight"] = CheckpointBinding("attn.proj.weight")
        bindings["proj.bias"] = CheckpointBinding("attn.proj.bias")

        pad_inter = padded_inter - config.intermediate_size
        if pad_inter > 0:
            bindings["linear_fc1.weight"] = CheckpointBinding(
                "mlp.linear_fc1.weight", (TensorTransform.pad(axis=0, before=0, after=pad_inter),)
            )
            bindings["linear_fc1.bias"] = CheckpointBinding(
                "mlp.linear_fc1.bias", (TensorTransform.pad(axis=0, before=0, after=pad_inter),)
            )
            bindings["linear_fc2.weight"] = CheckpointBinding(
                "mlp.linear_fc2.weight", (TensorTransform.pad(axis=1, before=0, after=pad_inter),)
            )
            bindings["linear_fc2.bias"] = CheckpointBinding("mlp.linear_fc2.bias")
        else:
            bindings["linear_fc1.weight"] = CheckpointBinding("mlp.linear_fc1.weight")
            bindings["linear_fc1.bias"] = CheckpointBinding("mlp.linear_fc1.bias")
            bindings["linear_fc2.weight"] = CheckpointBinding("mlp.linear_fc2.weight")
            bindings["linear_fc2.bias"] = CheckpointBinding("mlp.linear_fc2.bias")
        self.set_checkpoint_bindings(bindings)

    def forward(self, hidden: Tensor, context: Tensor, valid: Tensor) -> Tensor:
        keep = reshape(greater(valid, 0.0), (self.window, 1))
        zero = full((1, 1), 0.0, dtype="float16")
        context = where(reshape(keep, (1, 1, self.window, 1)), context, full((1, 1, 1, 1), 0.0, dtype="float16"))
        attn_out = self.proj(reshape(transpose(context, (0, 2, 1, 3)), (self.window, self.inner)))
        hidden = add(hidden, attn_out)
        mlp_out = self.linear_fc2(gelu(self.linear_fc1(self.norm2(hidden)), approximate=self.approximate))
        return where(keep, add(hidden, mlp_out), zero)


class QwenVisionMerger(nn.Model):
    def __init__(
        self,
        config: QwenDynamicVisionConfig,
        patches: int,
        bits: int | None,
        *,
        use_postshuffle_norm: bool,
    ) -> None:
        self.merged_tokens = patches // config.merge_area
        self.merged_dim = config.merged_dim
        self.use_postshuffle_norm = use_postshuffle_norm
        norm_dim = self.merged_dim if use_postshuffle_norm else config.hidden_size
        self.norm = nn.LayerNorm(norm_dim, eps=config.layer_norm_eps)
        self.linear_fc1 = _make_linear(self.merged_dim, self.merged_dim, bias=True, bits=bits)
        self.linear_fc2 = _make_linear(self.merged_dim, config.out_hidden_size, bias=True, bits=bits)

    def forward(self, hidden: Tensor) -> Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(reshape(hidden, (self.merged_tokens, self.merged_dim)))
        else:
            x = reshape(self.norm(hidden), (self.merged_tokens, self.merged_dim))
        return self.linear_fc2(gelu(self.linear_fc1(x), approximate=False))


def build_qwen_dynamic_vision_encoder(
    config: QwenDynamicVisionConfig,
    *,
    patch_capacity: int = 2304,
    window: int | None = None,
    bits: int = 8,
    attention_bits: int | None = None,
    ffn_bits: int | None = None,
    kv_precision: str = "float16",
    name: str = "vision_encoder_dynamic",
) -> ComponentGraph:
    """Build a single-bucket dynamic Qwen3-VL / Qwen3.5 ViT ComponentGraph."""
    capacity = int(patch_capacity)
    if window is None:
        window = (
            512
            if capacity % 512 == 0
            else (768 if capacity % 768 == 0 else (256 if capacity % 256 == 0 else capacity))
        )
    if type(window) is not int or window <= 0 or window % 32 or window % config.merge_area:
        raise ValueError("vision window must be a positive multiple of 32 and merge_area")
    if type(capacity) is not int or capacity <= 0 or capacity % window:
        raise ValueError("vision capacity must be a positive multiple of the window")

    attn_bits = bits if attention_bits is None else attention_bits
    mlp_bits = bits if ffn_bits is None else ffn_bits
    width, heads, dim = config.hidden_size, config.num_heads, config.padded_head_dim
    prefix = config.checkpoint_prefix

    inputs = {
        "pixel_values": tir.TensorSpec((capacity, config.patch_input_dim)),
        "pos_indices": tir.TensorSpec((capacity * 4,), "int32"),
        "pos_weights": tir.TensorSpec((capacity * 4,)),
        "rope_cos": tir.TensorSpec((1, 1, capacity, dim)),
        "rope_sin": tir.TensorSpec((1, 1, capacity, dim)),
        "attention_mask": tir.TensorSpec((1, 1, 1, capacity)),
        "valid_patch_mask": tir.TensorSpec((capacity,)),
        "active_patches": tir.TensorSpec((1,), "int32"),
    }
    output_names = ["image_embeds", *(f"deepstack_{idx}" for idx in range(len(config.deepstack_visual_indexes)))]
    outputs = {
        key: tir.TensorSpec((capacity // config.merge_area, config.out_hidden_size))
        for key in output_names
    }

    bindings = GraphBuilder(bits)
    graph = tir.GraphBuilder(inputs, input_layouts={"rope_cos": "4W32C", "rope_sin": "4W32C"})
    active = graph.input("active_patches")
    state = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_hidden")
    residual = graph.buffer(tir.TensorSpec((capacity, width)), name="vision_residual")

    entry = bindings.stage(QwenVisionEntry(config, window, bits))
    with graph.loop(1) as layer:
        with graph.loop(active, capacity=capacity // window, tile=window) as index:
            graph.call(
                entry,
                graph.view(graph.input("pixel_values"), (window, config.patch_input_dim), axis=0, index=index),
                graph.view(graph.input("pos_indices"), (window * 4,), axis=0, index=index),
                graph.view(graph.input("pos_weights"), (window * 4,), axis=0, index=index),
                graph.view(graph.input("valid_patch_mask"), (window,), axis=0, index=index),
                outputs=(graph.view(state, (window, width), axis=0, index=index),),
                layer=layer,
            )

    qkv_shape = (1, heads, capacity, dim)
    qkv = tuple(
        graph.buffer(spec, name=label, native=True)
        for spec, label in zip(
            qkv_workspace_specs(qkv_shape, kv_precision=kv_precision),
            ("vision_query", "vision_key", "vision_value"),
            strict=True,
        )
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="vision_context")
    tiles, head_tile = preferred_static_attention_config(heads, dim, capacity=capacity)
    attention = replace(
        bindings.stage(StaticAttentionStage(tiles=tiles, head_tile=head_tile)),
        native_io=True,
        codegen_backend="cpp-v2",
    )

    def emit_layer(source: Any, target: Any, indices: Sequence[int], layer: Any) -> None:
        projection = bindings.stage(
            QwenVisionProjection(config, window, attn_bits, kv_precision),
            prefix=f"{prefix}.blocks",
            indices=indices,
        )
        post = bindings.stage(
            QwenVisionPostAttention(config, window, attn_bits, mlp_bits),
            prefix=f"{prefix}.blocks",
            indices=indices,
        )
        with graph.loop(active, capacity=capacity // window, tile=window) as index:
            graph.call(
                projection,
                graph.view(source, (window, width), axis=0, index=index),
                graph.view(graph.input("rope_cos"), (1, 1, window, dim), axis=2, index=index),
                graph.view(graph.input("rope_sin"), (1, 1, window, dim), axis=2, index=index),
                graph.view(graph.input("valid_patch_mask"), (window,), axis=0, index=index),
                outputs=tuple(graph.view(buf, (1, heads, window, dim), axis=2, index=index) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            graph.input("attention_mask"),
            active,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active, capacity=capacity // window, tile=window) as index:
            graph.call(
                post,
                graph.view(source, (window, width), axis=0, index=index),
                graph.view(context, (1, heads, window, dim), axis=2, index=index),
                graph.view(graph.input("valid_patch_mask"), (window,), axis=0, index=index),
                outputs=(graph.view(target, (window, width), axis=0, index=index),),
                layer=layer,
            )

    def merge(hidden: Any, output: str, stage_prefix: str, *, postshuffle: bool) -> Any:
        stage = bindings.stage(
            QwenVisionMerger(config, window, bits, use_postshuffle_norm=postshuffle),
            prefix=stage_prefix,
        )
        result = graph.buffer(outputs[output], name=output)
        with graph.loop(1) as layer:
            with graph.loop(active, capacity=capacity // window, tile=window) as index:
                graph.call(
                    stage,
                    graph.view(hidden, (window, width), axis=0, index=index),
                    outputs=(
                        graph.view(
                            result,
                            (window // config.merge_area, config.out_hidden_size),
                            axis=0,
                            index=index,
                        ),
                    ),
                    layer=layer,
                )
        return result

    results: dict[str, Any] = {}
    start = 0
    num_taps = len(config.deepstack_visual_indexes)
    for tap, end in enumerate((*[i + 1 for i in config.deepstack_visual_indexes], config.depth)):
        if end > start:
            previous = state
            state = append_ping_pong_layers(graph, (start, end), state, residual, emit_layer)
            if state is residual:
                residual = previous
        if tap < num_taps:
            out_key = f"deepstack_{tap}"
            results[out_key] = merge(state, out_key, f"{prefix}.deepstack_merger_list.{tap}", postshuffle=True)
        start = end
    results["image_embeds"] = merge(state, "image_embeds", f"{prefix}.merger", postshuffle=False)
    return bindings.finish(
        name,
        "vision_encoder",
        graph.build({key: results[key] for key in outputs}),
        inputs,
        outputs,
    )


class QwenDynamicVisionPipeline(CraftExportPipeline):
    """Single-bucket dynamic Craft pipeline for Qwen3-VL / Qwen3.5 vision encoders."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        model_name: str,
        patch_capacity: int = 2304,
        window: int | None = None,
        int8: bool = False,
        quant_groups: dict[str, Any] | None = None,
        expected_num_layers: int | None = None,
    ) -> None:
        super().__init__(model_dir=model_dir, model_name=model_name)
        self.patch_capacity = int(patch_capacity)
        self.window = window
        self.bits = 4 if (not int8 and (quant_groups or {}).get("vision") == 4) else 8
        self.expected_num_layers = expected_num_layers

    def worker_kwargs(self) -> dict[str, Any]:
        return {
            **super().worker_kwargs(),
            "patch_capacity": self.patch_capacity,
            "window": self.window,
            "bits": self.bits,
            "expected_num_layers": self.expected_num_layers,
        }

    def config(self) -> QwenDynamicVisionConfig:
        cfg = QwenDynamicVisionConfig.from_model_dir(self.model_dir)
        if self.expected_num_layers is not None and cfg.depth != self.expected_num_layers:
            raise ValueError(f"vision checkpoint has {cfg.depth} layers, expected {self.expected_num_layers}")
        return cfg

    def build_graphs(self) -> list[CraftGraphSpec]:
        cfg = self.config()
        built = build_qwen_dynamic_vision_encoder(
            cfg,
            patch_capacity=self.patch_capacity,
            window=self.window,
            bits=self.bits,
            kv_precision="hmfp8",
            name=format_graph_name(self.model_name, "vision_encoder", "dynamic"),
        )
        return [
            CraftGraphSpec(
                component="vision_encoder",
                bucket="dynamic",
                name=built.name,
                weight_group="vision_encoder",
                program=built.program,
                registry=built.registry,
                compile_options=default_cpp_v2_build_options(),
            )
        ]

    def lookup_assets(self) -> dict[str, LookupAsset]:
        return {}


def export_vision_craft_bundle(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    cache_dir: str,
    patch_capacity: int = 2304,
    window: int | None = None,
    int8: bool = False,
    quant_groups: dict[str, Any] | None = None,
    expected_num_layers: int | None = None,
    debug_dir: str | None = None,
):
    """Build and materialize the single-bucket dynamic Qwen vision CraftBundle."""
    pipeline = QwenDynamicVisionPipeline(
        model_dir=model_dir,
        model_name=model_name,
        patch_capacity=patch_capacity,
        window=window,
        int8=int8,
        quant_groups=quant_groups,
        expected_num_layers=expected_num_layers,
    )
    return pipeline.export_bundle(output_dir=output_dir, cache_dir=cache_dir, debug_dir=debug_dir)
