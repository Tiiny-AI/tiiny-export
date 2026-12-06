"""FLUX 3 split DiT Craft modules and checkpoint bindings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from tiiny_craft import (
    HMFP,
    CheckpointBinding,
    Slice,
    Tensor,
    TensorTransform,
    add,
    matmul,
    mul,
    nn,
    reshape,
    silu,
)
from tiiny_export.exporters.common.craft.graph import (
    interleaved_to_half_rotate_norm,
    interleaved_to_half_rotate_proj,
)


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
    def __init__(self, config: TransformerConfig, *, bits: int) -> None:
        self.heads = config.heads
        self.head_dim = config.head_dim
        self.hidden = config.hidden
        self.q_proj = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)
        self.k_proj = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)
        self.v_proj = nn.Linear(self.hidden, self.hidden, bits=bits, bias=False)
        self.query_norm = nn.RMSNorm(self.head_dim, eps=config.eps)
        self.key_norm = nn.RMSNorm(self.head_dim, eps=config.eps)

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
            Slice(0, self.time_row, self.time_row + 1)(timestep_frequency),
            (1, 1, self.timestep_channels),
        )
        t_ref = reshape(Slice(0, 2, 3)(timestep_frequency), (1, 1, self.timestep_channels))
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
