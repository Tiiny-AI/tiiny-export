"""FLUX 3 split DiT Craft modules and checkpoint bindings."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import gcd
from typing import Any, Literal

import tiiny_ir as tir

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    RoPE,
    Tensor,
    TensorTransform,
    add,
    matmul,
    mul,
    nn,
    reshape,
    silu,
    slice_tensor,
    transpose,
)
from tiiny_export.exporters.common.craft.attention import (
    StaticAttentionStage,
    pack_kv_if_hmfp8,
    qkv_workspace_specs,
)
from tiiny_export.exporters.common.craft.graph import (
    GraphBuilder,
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)
from tiiny_export.exporters.common.craft.schedule import (
    CopyHidden,
    append_ping_pong_layers,
    copy_windowed_prefix,
)

from ..specs import SPLIT_MODE_SLOTS


StreamMode = Literal["image", "reference", "text"]


@dataclass(frozen=True)
class TransformerConfig:
    hidden: int = 3072
    heads: int = 24
    depth: int = 5
    depth_single: int = 28
    mlp_ratio: float = 3.0
    in_channels_image: int = 128
    in_channels_reference: int = 128
    out_channels: int = 128
    timestep_channels: int = 256
    eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    @property
    def mlp_hidden(self) -> int:
        return int(self.hidden * self.mlp_ratio)

    @classmethod
    def from_dict(cls, data: dict) -> TransformerConfig:
        dit = data.get("dit", data)
        if "hidden" in dit:
            in_ch = dit.get("in_channels", {})
            return cls(
                hidden=int(dit["hidden"]),
                heads=int(dit["heads"]),
                depth=int(dit["depth"]),
                depth_single=int(dit["depth_single"]),
                mlp_ratio=float(dit.get("mlp_ratio", 3.0)),
                in_channels_image=int(in_ch.get("image", 128)) if isinstance(in_ch, dict) else int(in_ch),
                in_channels_reference=int(in_ch.get("image_cond", 128)) if isinstance(in_ch, dict) else int(in_ch),
                out_channels=int(in_ch.get("image", 128)) if isinstance(in_ch, dict) else int(in_ch),
                timestep_channels=int(dit.get("timestep_channels", 256)),
                eps=float(dit.get("eps", 1e-6)),
            )
        heads = int(dit.get("num_attention_heads", 24))
        head_dim = int(dit.get("attention_head_dim", 128))
        return cls(
            hidden=heads * head_dim,
            heads=heads,
            depth=int(dit.get("num_layers", 5)),
            depth_single=int(dit.get("num_single_layers", 28)),
            mlp_ratio=float(dit.get("mlp_ratio", 3.0)),
            in_channels_image=int(dit.get("in_channels", 128)),
            in_channels_reference=int(dit.get("cond_in_channels", dit.get("in_channels", 128))),
            out_channels=int(dit.get("in_channels", 128)),
            timestep_channels=int(dit.get("timestep_channels", 256)),
            eps=float(dit.get("eps", 1e-6)),
        )

    def __post_init__(self) -> None:
        if min(self.hidden, self.heads, self.depth, self.depth_single, self.timestep_channels) <= 0:
            raise ValueError("FLUX 3 transformer dimensions and depths must be positive")
        if self.hidden % self.heads or self.head_dim % 64 or self.hidden % 64 or self.mlp_hidden % 64:
            raise ValueError("FLUX 3 transformer hidden, head_dim, and mlp_hidden must be 64-aligned")


def dit_layer_norm(config: TransformerConfig, residual_scale: float) -> nn.LayerNorm:
    return nn.LayerNorm(
        config.hidden,
        eps=config.eps / (residual_scale * residual_scale),
        elementwise_affine=False,
    )


class Flux3TimeMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, bits: int) -> None:
        self.in_layer = nn.Linear(in_dim, hidden, bits=bits, bias=False)
        self.out_layer = nn.Linear(hidden, hidden, bits=bits, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(silu(self.in_layer(x)))


class Flux3ModeModulation(nn.Module):
    def __init__(self, hidden: int, bits: int, *, source_key: str, absolute: bool = False) -> None:
        self.shift_proj = nn.Linear(hidden, hidden, bits=bits, bias=False)
        self.scale_proj = nn.Linear(hidden, hidden, bits=bits, bias=False)
        self.gate_proj = nn.Linear(hidden, hidden, bits=bits, bias=False)
        self._configure_bindings(hidden, source_key, absolute)

    def _configure_bindings(self, hidden: int, source_key: str, absolute: bool) -> None:
        self.set_checkpoint_bindings(
            {
                "shift_proj.weight": CheckpointBinding(
                    source_key, (TensorTransform.narrow(axis=0, start=0, length=hidden),), absolute=absolute
                ),
                "scale_proj.weight": CheckpointBinding(
                    source_key, (TensorTransform.narrow(axis=0, start=hidden, length=hidden),), absolute=absolute
                ),
                "gate_proj.weight": CheckpointBinding(
                    source_key, (TensorTransform.narrow(axis=0, start=2 * hidden, length=hidden),), absolute=absolute
                ),
            }
        )

    def forward(self, vec: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        activated = silu(vec)
        return self.shift_proj(activated), self.scale_proj(activated), self.gate_proj(activated)


class Flux3AttentionQKV(nn.Module):
    def __init__(self, config: TransformerConfig, *, tokens: int, bits: int) -> None:
        self.tokens = tokens
        self.heads = config.heads
        self.head_dim = config.head_dim
        self.hidden = config.hidden
        self.q_proj = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)
        self.k_proj = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)
        self.v_proj = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)
        self.query_norm = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.key_norm = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.rope = RoPE()

    @staticmethod
    def binding_map(config: TransformerConfig) -> dict[str, CheckpointBinding]:
        proj_tf = interleaved_to_half_rotate_proj(config.heads, config.head_dim, config.hidden)
        norm_tf = interleaved_to_half_rotate_norm(config.head_dim)
        return {
            "q_proj.weight": CheckpointBinding("q_proj.weight", proj_tf),
            "k_proj.weight": CheckpointBinding("k_proj.weight", proj_tf),
            "v_proj.weight": CheckpointBinding("v_proj.weight"),
            "query_norm.weight": CheckpointBinding("norm.query_norm.scale", norm_tf),
            "key_norm.weight": CheckpointBinding("norm.key_norm.scale", norm_tf),
        }

    def forward(self, normalized: Tensor, cosine: Tensor, sine: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        qkv_shape = (1, self.tokens, self.heads, self.head_dim)
        q_normed = self.query_norm(reshape(self.q_proj(normalized), qkv_shape))
        k_normed = self.key_norm(reshape(self.k_proj(normalized), qkv_shape))
        query = mul(transpose(self.rope(q_normed, cosine, sine), (0, 2, 1, 3)), self.head_dim**-0.5)
        key = transpose(self.rope(k_normed, cosine, sine), (0, 2, 1, 3))
        value = transpose(reshape(self.v_proj(normalized), qkv_shape), (0, 2, 1, 3))
        return query, key, value


class Flux3AttentionOut(nn.Module):
    def __init__(self, config: TransformerConfig, *, bits: int) -> None:
        self.hidden = config.hidden
        self.attn_out = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)

    @staticmethod
    def binding_map(residual_scale: float) -> dict[str, CheckpointBinding]:
        return {
            "attn_out.weight": CheckpointBinding(
                "attn_out.weight", (TensorTransform.scale(1.0 / residual_scale),)
            ),
        }

    def forward(self, context: Tensor) -> Tensor:
        return self.attn_out(context)


class Flux3FeedForward(nn.Module):
    def __init__(self, config: TransformerConfig, *, bits: int) -> None:
        hidden = config.hidden
        mlp_hidden = config.mlp_hidden
        self.gate_proj = nn.Linear(hidden, mlp_hidden, bits=bits, bias=False)
        self.up_proj = nn.Linear(hidden, mlp_hidden, bits=bits, bias=False)
        self.mlp_out = nn.Linear(mlp_hidden, hidden, bits=bits, bias=False)

    @staticmethod
    def binding_map(config: TransformerConfig, residual_scale: float) -> dict[str, CheckpointBinding]:
        mlp_hidden = config.mlp_hidden
        return {
            "gate_proj.weight": CheckpointBinding(
                "mlp_in.weight", (TensorTransform.narrow(axis=0, start=0, length=mlp_hidden),)
            ),
            "up_proj.weight": CheckpointBinding(
                "mlp_in.weight", (TensorTransform.narrow(axis=0, start=mlp_hidden, length=mlp_hidden),)
            ),
            "mlp_out.weight": CheckpointBinding(
                "mlp_out.weight", (TensorTransform.scale(1.0 / residual_scale),)
            ),
        }

    def forward(self, x: Tensor) -> Tensor:
        return self.mlp_out(mul(silu(self.gate_proj(x)), self.up_proj(x)))


class Flux3StreamTimeEmbedder(nn.Model):
    def __init__(self, config: TransformerConfig, *, mode: StreamMode, bits: int) -> None:
        self.time_row = 0 if mode == "image" else 1
        self.timestep_channels = config.timestep_channels
        self.time_in = Flux3TimeMLP(config.timestep_channels, config.hidden, bits)
        self.ref_time_in = Flux3TimeMLP(config.timestep_channels, config.hidden, bits)
        self._configure_bindings()

    def _configure_bindings(self) -> None:
        self.set_checkpoint_bindings(
            {
                "time_in.in_layer.weight": CheckpointBinding("time_in.in_layer.weight", absolute=True),
                "time_in.out_layer.weight": CheckpointBinding("time_in.out_layer.weight", absolute=True),
                "ref_time_in.in_layer.weight": CheckpointBinding("ref_time_in.in_layer.weight", absolute=True),
                "ref_time_in.out_layer.weight": CheckpointBinding("ref_time_in.out_layer.weight", absolute=True),
            }
        )

    def forward(self, timestep_frequency: Tensor) -> Tensor:
        t_cur = reshape(
            slice_tensor(timestep_frequency, 0, self.time_row, self.time_row + 1),
            (1, 1, self.timestep_channels),
        )
        t_ref = reshape(slice_tensor(timestep_frequency, 0, 2, 3), (1, 1, self.timestep_channels))
        return add(self.time_in(t_cur), self.ref_time_in(t_ref))


class Flux3InputProjection(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        mode: StreamMode,
        residual_scale: float,
        bits: int,
    ) -> None:
        if mode == "text":
            self.input_projection = None
            return
        in_ch = config.in_channels_image if mode == "image" else config.in_channels_reference
        emb_key = "image" if mode == "image" else "image_cond"
        self.input_projection = nn.Linear(in_ch, config.hidden, bits=bits, bias=False)
        self._configure_bindings(emb_key, residual_scale)

    def _configure_bindings(self, emb_key: str, residual_scale: float) -> None:
        self.set_checkpoint_bindings(
            {
                "input_projection.weight": CheckpointBinding(
                    f"emb_in.{emb_key}.weight",
                    (TensorTransform.scale(1.0 / residual_scale),),
                    absolute=True,
                ),
            }
        )


class Flux3EarlyModulation(nn.Model):
    def __init__(self, config: TransformerConfig, *, mode: StreamMode, bits: int) -> None:
        mod_key = {"image": "image", "reference": "image_cond", "text": "txt"}[mode]
        source_key = f"early_stream_modulations.{mod_key}.lin.weight"
        self.early_mod = Flux3ModeModulation(config.hidden, bits, source_key=source_key, absolute=True)

    def forward(self, vec: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.early_mod(vec)


class Flux3StreamTail(nn.Model):
    def __init__(self, config: TransformerConfig, *, mode: StreamMode, bits: int) -> None:
        mod_key = {"image": "image", "reference": "image_cond", "text": "txt"}[mode]
        source_key = f"single_stream_modulations.{mod_key}.lin.weight"
        self.single_mod = Flux3ModeModulation(config.hidden, bits, source_key=source_key, absolute=True)

    def forward(self, vec: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.single_mod(vec)


class Flux3JointModulationSelect(nn.Model):
    def forward(
        self, mode_selector: Tensor, shift: Tensor, scale: Tensor, gate: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        return (
            matmul(mode_selector, shift, precision=HMFP(8, 8)),
            matmul(mode_selector, scale, precision=HMFP(8, 8)),
            matmul(mode_selector, gate, precision=HMFP(8, 8)),
        )


class Flux3OutputHead(nn.Model):
    def __init__(self, config: TransformerConfig, *, residual_scale: float, bits: int) -> None:
        hidden = config.hidden
        self.shift_proj = nn.Linear(hidden, hidden, bits=bits, bias=False)
        self.scale_proj = nn.Linear(hidden, hidden, bits=bits, bias=False)
        self.norm = dit_layer_norm(config, residual_scale)
        self.linear = nn.Linear(hidden, config.out_channels, bits=bits, bias=False)
        self._configure_bindings(hidden)

    def _configure_bindings(self, hidden: int) -> None:
        self.set_checkpoint_bindings(
            {
                "shift_proj.weight": CheckpointBinding(
                    "final_layer.image.adaLN_modulation.1.weight",
                    (TensorTransform.narrow(axis=0, start=0, length=hidden),),
                    absolute=True,
                ),
                "scale_proj.weight": CheckpointBinding(
                    "final_layer.image.adaLN_modulation.1.weight",
                    (TensorTransform.narrow(axis=0, start=hidden, length=hidden),),
                    absolute=True,
                ),
                "linear.weight": CheckpointBinding("final_layer.image.linear.weight", absolute=True),
            }
        )

    def forward(self, hidden_states: Tensor, time_vector: Tensor) -> Tensor:
        activated = silu(time_vector)
        shift = self.shift_proj(activated)
        scale = self.scale_proj(activated)
        normalized = add(mul(self.norm(hidden_states), add(scale, 1.0)), shift)
        return self.linear(normalized)


class WindowProjection(Flux3InputProjection):
    def __init__(
        self,
        config: TransformerConfig,
        tokens: int,
        *,
        mode: StreamMode,
        residual_scale: float,
        bits: int,
    ) -> None:
        super().__init__(config, mode=mode, residual_scale=residual_scale, bits=bits)
        self.tokens = tokens

    def forward(self, tokens: Tensor) -> Tensor:
        return tokens if self.input_projection is None else self.input_projection(tokens)


class WindowQKV(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        tokens: int,
        *,
        residual_scale: float,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        del ffn_bits
        self.tokens = tokens
        self.layer_norm = dit_layer_norm(config, residual_scale)
        self.attention = Flux3AttentionQKV(
            config,
            tokens=tokens,
            bits=bits if attention_bits is None else attention_bits,
        )
        self._configure_bindings(config)

    def _configure_bindings(self, config: TransformerConfig) -> None:
        self.set_checkpoint_bindings(
            {f"attention.{k}": v for k, v in Flux3AttentionQKV.binding_map(config).items()}
        )

    def forward(
        self, hidden: Tensor, cosine: Tensor, sine: Tensor, shift: Tensor, scale: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        normalized = add(mul(self.layer_norm(hidden), add(scale, 1.0)), shift)
        q, k, v = self.attention(normalized, cosine, sine)
        k, v = pack_kv_if_hmfp8(k, v, kv_precision="hmfp8")
        return q, k, v


class WindowPost(nn.Model):
    def __init__(
        self,
        config: TransformerConfig,
        tokens: int,
        *,
        residual_scale: float,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        self.tokens = tokens
        self.layer_norm = dit_layer_norm(config, residual_scale)
        self.attention = Flux3AttentionOut(
            config,
            bits=bits if attention_bits is None else attention_bits,
        )
        self.feed_forward = Flux3FeedForward(
            config,
            bits=bits if ffn_bits is None else ffn_bits,
        )
        self._configure_bindings(config, residual_scale)

    def _configure_bindings(self, config: TransformerConfig, residual_scale: float) -> None:
        self.set_checkpoint_bindings(
            {
                **{f"attention.{k}": v for k, v in Flux3AttentionOut.binding_map(residual_scale).items()},
                **{f"feed_forward.{k}": v for k, v in Flux3FeedForward.binding_map(config, residual_scale).items()},
            }
        )

    def forward(
        self, hidden: Tensor, context: Tensor, shift: Tensor, scale: Tensor, gate: Tensor
    ) -> Tensor:
        normalized = add(mul(self.layer_norm(hidden), add(scale, 1.0)), shift)
        merged = reshape(transpose(context, (0, 2, 1, 3)), (1, self.tokens, self.attention.hidden))
        # Flux3 branches share AdaLN; FFN does not consume the attention residual.
        delta = add(self.attention(merged), self.feed_forward(normalized))
        return add(hidden, mul(gate, delta))


class JointQKV(WindowQKV):
    def __init__(
        self,
        config: TransformerConfig,
        tokens: int,
        *,
        residual_scale: float,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        super().__init__(
            config,
            tokens,
            residual_scale=residual_scale,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        )
        self.select = Flux3JointModulationSelect()

    def forward(
        self,
        hidden: Tensor,
        cosine: Tensor,
        sine: Tensor,
        selector: Tensor,
        shift: Tensor,
        scale: Tensor,
        gate: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        shift_sel, scale_sel, _ = self.select(selector, shift, scale, gate)
        return super().forward(hidden, cosine, sine, shift_sel, scale_sel)


class JointPost(WindowPost):
    def __init__(
        self,
        config: TransformerConfig,
        tokens: int,
        *,
        residual_scale: float,
        bits: int,
        attention_bits: int | None = None,
        ffn_bits: int | None = None,
    ) -> None:
        super().__init__(
            config,
            tokens,
            residual_scale=residual_scale,
            bits=bits,
            attention_bits=attention_bits,
            ffn_bits=ffn_bits,
        )
        self.select = Flux3JointModulationSelect()

    def forward(
        self,
        hidden: Tensor,
        context: Tensor,
        selector: Tensor,
        shift: Tensor,
        scale: Tensor,
        gate: Tensor,
    ) -> Tensor:
        shift_sel, scale_sel, gate_sel = self.select(selector, shift, scale, gate)
        return super().forward(hidden, context, shift_sel, scale_sel, gate_sel)


class WindowOutput(Flux3OutputHead):
    pass


def _append_trunk(
    graph: tir.GraphBuilder,
    builder: GraphBuilder,
    config: TransformerConfig,
    *,
    hidden: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    mode_selector: tir.TensorHandle | None,
    tokens: int,
    prefix: str,
    depth: int,
    modulation: tuple[tir.TensorHandle, ...],
    residual_scale: float,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
    prepared: bool = False,
) -> tir.TensorHandle:
    width, heads, dim = config.hidden, config.heads, config.head_dim
    qw, pw = gcd(tokens, 1024), gcd(tokens, 512)
    shape = (1, tokens, width)
    state = hidden if prepared else graph.buffer(tir.TensorSpec(shape), name="hidden_workspace")
    residual = graph.buffer(tir.TensorSpec(shape), name="residual_workspace")
    if not prepared:
        copy_windowed_prefix(
            graph,
            builder.stage(CopyHidden()),
            hidden,
            state,
            active_tokens,
            capacity=tokens,
            window_size=pw,
            window_shape=(1, pw, width),
        )
    qkv_shape = (1, heads, tokens, dim)
    q_spec, k_spec, v_spec = qkv_workspace_specs(qkv_shape, kv_precision="hmfp8")
    qkv = (
        graph.buffer(q_spec, name="query", native=True),
        graph.buffer(k_spec, name="key", native=True),
        graph.buffer(v_spec, name="value", native=True),
    )
    context = graph.buffer(tir.TensorSpec(qkv_shape), name="context")
    attention = builder.stage(StaticAttentionStage(tiles=(512, 1024)), native_io=True)
    joint = mode_selector is not None

    def mod_inputs(window: Any, size: int) -> tuple[tir.TensorHandle, ...]:
        if mode_selector is None:
            return modulation
        selector = graph.view(mode_selector, (1, size, SPLIT_MODE_SLOTS), axis=1, index=window)
        return (selector, *modulation)

    def emit(source: tir.TensorHandle, target: tir.TensorHandle, indices: Sequence[int], layer: Any) -> None:
        qkv_cls = JointQKV if joint else WindowQKV
        post_cls = JointPost if joint else WindowPost
        project = builder.stage(
            qkv_cls(
                config,
                qw,
                residual_scale=residual_scale,
                bits=bits,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
            ),
            prefix=prefix,
            indices=indices,
        )
        post = builder.stage(
            post_cls(
                config,
                pw,
                residual_scale=residual_scale,
                bits=bits,
                attention_bits=attention_bits,
                ffn_bits=ffn_bits,
            ),
            prefix=prefix,
            indices=indices,
        )
        with graph.loop(active_tokens, capacity=tokens // qw, tile=qw) as window:
            qkv_mods = mod_inputs(window, qw) if joint else modulation[:2]
            graph.call(
                project,
                graph.view(source, (1, qw, width), axis=1, index=window),
                graph.view(rope_cos, (1, qw, 1, dim), axis=1, index=window),
                graph.view(rope_sin, (1, qw, 1, dim), axis=1, index=window),
                *qkv_mods,
                outputs=tuple(graph.view(buf, (1, heads, qw, dim), axis=2, index=window) for buf in qkv),
                layer=layer,
            )
        graph.call(
            attention,
            *qkv,
            attention_mask,
            active_tokens,
            outputs=(graph.view(context, qkv_shape),),
            layer=layer,
        )
        with graph.loop(active_tokens, capacity=tokens // pw, tile=pw) as window:
            graph.call(
                post,
                graph.view(source, (1, pw, width), axis=1, index=window),
                graph.view(context, (1, heads, pw, dim), axis=2, index=window),
                *mod_inputs(window, pw),
                outputs=(graph.view(target, (1, pw, width), axis=1, index=window),),
                layer=layer,
            )

    return append_ping_pong_layers(graph, (0, depth), state, residual, emit)


def compose_stream(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    mode: StreamMode,
    tokens: int,
    token_states: tir.TensorHandle,
    timestep_frequency: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    residual_scale: float,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
) -> tuple[tir.TensorHandle, tir.TensorHandle, tir.TensorHandle, tir.TensorHandle, tir.TensorHandle]:
    """Wire one single-modality early DiT stream and return hidden, shift, scale, gate, and time vector."""
    mod_key = {"image": "image", "reference": "image_cond", "text": "txt"}[mode]
    in_dim = (
        config.hidden
        if mode == "text"
        else (config.in_channels_image if mode == "image" else config.in_channels_reference)
    )
    vec = graph.call(
        builder.stage(Flux3StreamTimeEmbedder(config, mode=mode, bits=bits)),
        timestep_frequency,
        outputs=1,
    )
    modulation = graph.call(
        builder.stage(Flux3EarlyModulation(config, mode=mode, bits=bits), prefix=f"stream.{mod_key}"),
        vec,
        outputs=3,
    )
    hidden = graph.buffer(tir.TensorSpec((1, tokens, config.hidden)), name="projected_tokens")
    window = gcd(tokens, 512)
    projection = builder.stage(
        WindowProjection(config, window, mode=mode, bits=bits, residual_scale=residual_scale),
        prefix=f"stream.{mod_key}",
    )
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=tokens // window, tile=window) as index:
            graph.call(
                projection,
                graph.view(token_states, (1, window, in_dim), axis=1, index=index),
                outputs=(graph.view(hidden, (1, window, config.hidden), axis=1, index=index),),
                layer=layer,
            )
    prefix = "txt_mode_blocks" if mode == "text" else f"content_mode_blocks.{mod_key}"
    hidden_out = _append_trunk(
        graph,
        builder,
        config,
        hidden=hidden,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        active_tokens=active_tokens,
        mode_selector=None,
        tokens=tokens,
        prefix=prefix,
        depth=config.depth,
        modulation=modulation,
        residual_scale=residual_scale,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
        prepared=True,
    )
    shift, scale, gate = graph.call(
        builder.stage(Flux3StreamTail(config, mode=mode, bits=bits), prefix=f"stream_tail.{mod_key}"),
        vec,
        outputs=3,
    )
    return hidden_out, shift, scale, gate, vec


def compose_joint(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    tokens: int,
    hidden_states: tir.TensorHandle,
    rope_cos: tir.TensorHandle,
    rope_sin: tir.TensorHandle,
    attention_mask: tir.TensorHandle,
    mode_selector: tir.TensorHandle,
    shift: tir.TensorHandle,
    scale: tir.TensorHandle,
    gate: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    residual_scale: float,
    bits: int,
    attention_bits: int | None,
    ffn_bits: int | None,
) -> tir.TensorHandle:
    """Wire the 28-layer shared joint DiT trunk over concatenated modalities."""
    return _append_trunk(
        graph,
        builder,
        config,
        hidden=hidden_states,
        rope_cos=rope_cos,
        rope_sin=rope_sin,
        attention_mask=attention_mask,
        active_tokens=active_tokens,
        mode_selector=mode_selector,
        tokens=tokens,
        prefix="single_blocks",
        depth=config.depth_single,
        modulation=(shift, scale, gate),
        residual_scale=residual_scale,
        bits=bits,
        attention_bits=attention_bits,
        ffn_bits=ffn_bits,
    )


def compose_output(
    builder: GraphBuilder,
    graph: tir.GraphBuilder,
    config: TransformerConfig,
    *,
    tokens: int,
    hidden_states: tir.TensorHandle,
    time_vector: tir.TensorHandle,
    active_tokens: tir.TensorHandle,
    velocity_spec: tir.TensorSpec,
    residual_scale: float,
    bits: int,
) -> tir.TensorHandle:
    """Wire the windowed final AdaLN modulation and velocity output head."""
    window = gcd(tokens, 512)
    head = builder.stage(
        WindowOutput(config, residual_scale=residual_scale, bits=bits),
        prefix="final_layer.image",
    )
    velocity = graph.buffer(velocity_spec, name="velocity")
    with graph.loop(1) as layer:
        with graph.loop(active_tokens, capacity=tokens // window, tile=window) as index:
            graph.call(
                head,
                graph.view(hidden_states, (1, window, config.hidden), axis=1, index=index),
                time_vector,
                outputs=(graph.view(velocity, (1, window, config.out_channels), axis=1, index=index),),
                layer=layer,
            )
    return velocity
