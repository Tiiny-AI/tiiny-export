"""Native Craft SAM ViT-B image encoder for Unlimited-SVG."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import tiiny_ir as tir

from tiiny_craft import (
    CheckpointBinding,
    Pad,
    ProgramDefinition,
    Tensor,
    add,
    component,
    concat,
    define,
    gelu,
    matmul,
    mul,
    nn,
    program,
    reshape,
    softmax,
    transpose,
)
from tiiny_craft.ops.tensor import Slice
from tiiny_craft.weights.registry import BindingRegistry


def _make_linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = True,
    bits: Literal[4, 8] | None = None,
) -> nn.Linear:
    if bits is None:
        return nn.Linear(in_features, out_features, bias=bias, precision=None)
    return nn.Linear(in_features, out_features, bias=bias, bits=bits)


@dataclass(frozen=True)
class UnlimitedSVGSAMConfig:
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    patch_size: int = 16
    window_size: int = 14
    global_attn_indexes: tuple[int, ...] = (2, 5, 8, 11)
    out_chans: int = 256
    net2_channels: int = 512
    net3_channels: int = 1024
    layer_norm_eps: float = 1e-6
    global_q_rows: int = 8
    global_head_chunk: int = 4

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    @property
    def mlp_dim(self) -> int:
        return int(self.embed_dim * self.mlp_ratio)

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> UnlimitedSVGSAMConfig:
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        vision = raw.get("vision_config") or {}
        sam = (vision.get("width") or {}).get("sam_vit_b") or {}
        downsample = sam.get("downsample_channels") or [512, 1024]
        return cls(
            embed_dim=int(sam.get("width", 768)),
            depth=int(sam.get("layers", 12)),
            num_heads=int(sam.get("heads", 12)),
            global_attn_indexes=tuple(int(idx) for idx in sam.get("global_attn_indexes", (2, 5, 8, 11))),
            net2_channels=int(downsample[0]),
            net3_channels=int(downsample[1]),
        )

    def validate(self, *, image_size: int) -> None:
        if image_size <= 0 or image_size % (self.patch_size * 4):
            raise ValueError(f"SAM image_size must be a positive multiple of {self.patch_size * 4}, got {image_size}")
        if self.embed_dim % self.num_heads:
            raise ValueError("SAM embed_dim must be divisible by num_heads")
        if self.window_size < 1:
            raise ValueError("SAM window_size must be positive")


class UnlimitedSVGSAMStem(nn.Model):
    def __init__(self, config: UnlimitedSVGSAMConfig, *, image_size: int) -> None:
        grid = image_size // config.patch_size
        self.patch_proj = nn.Conv2d(
            3,
            config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
            bias=True,
            precision=None,
        )
        self._pos_embed_attr = f"pos_embed_{grid}"
        setattr(self, self._pos_embed_attr, nn.Parameter((1, grid, grid, config.embed_dim)))
        self.set_checkpoint_bindings(
            {
                "patch_proj.weight": CheckpointBinding("model.sam_model.patch_embed.proj.weight", absolute=True),
                "patch_proj.bias": CheckpointBinding("model.sam_model.patch_embed.proj.bias", absolute=True),
                self._pos_embed_attr: CheckpointBinding(f"model.sam_model.pos_embed.resized.{grid}", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, pixel_values: Tensor) -> Tensor:
        x = transpose(self.patch_proj(pixel_values), (0, 2, 3, 1))
        return add(x, getattr(self, self._pos_embed_attr).value())


class UnlimitedSVGSAMAttention(nn.Module):
    def __init__(
        self,
        config: UnlimitedSVGSAMConfig,
        *,
        grid_size: int,
        window_size: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.grid_size = grid_size
        self.window_size = window_size
        self.embed_dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.global_q_rows = math.gcd(grid_size, config.global_q_rows)
        self.global_head_chunk = math.gcd(config.num_heads, config.global_head_chunk)

        self.qkv = _make_linear(config.embed_dim, 3 * config.embed_dim, bias=True, bits=bits)
        self.proj = _make_linear(config.embed_dim, config.embed_dim, bias=True, bits=bits)
        rel_size = window_size if window_size > 0 else grid_size
        self._rel_pos_h_attr = f"rel_pos_h_{rel_size}"
        self._rel_pos_w_attr = f"rel_pos_w_{rel_size}"
        setattr(self, self._rel_pos_h_attr, nn.Parameter((rel_size, self.head_dim, rel_size)))
        setattr(self, self._rel_pos_w_attr, nn.Parameter((rel_size, self.head_dim, rel_size)))
        self.set_checkpoint_bindings(
            {
                self._rel_pos_h_attr: CheckpointBinding(f"rel_pos_h.table.{rel_size}"),
                self._rel_pos_w_attr: CheckpointBinding(f"rel_pos_w.table.{rel_size}"),
            }
        )

    def _window_attention(self, x: Tensor) -> Tensor:
        ws = self.window_size
        h_pad = (ws - self.grid_size % ws) % ws
        w_pad = h_pad
        hp = self.grid_size + h_pad
        wp = self.grid_size + w_pad
        nw_h = hp // ws
        nw_w = wp // ws
        nw = nw_h * nw_w
        ws_sq = ws * ws
        nh, hd, c = self.num_heads, self.head_dim, self.embed_dim

        padded = Pad((0, 0, 0, w_pad, 0, h_pad), mode="constant", value=0)(x) if (h_pad > 0 or w_pad > 0) else x
        windows = transpose(reshape(padded, (1, nw_h, ws, nw_w, ws, c)), (0, 1, 3, 2, 4, 5))
        windows = reshape(windows, (nw, ws, ws, c))

        qkv = self.qkv(windows)
        q = transpose(reshape(Slice(3, 0, c)(qkv), (nw, ws_sq, nh, hd)), (0, 2, 1, 3))
        k = transpose(reshape(Slice(3, c, 2 * c)(qkv), (nw, ws_sq, nh, hd)), (0, 2, 1, 3))
        v = transpose(reshape(Slice(3, 2 * c, 3 * c)(qkv), (nw, ws_sq, nh, hd)), (0, 2, 1, 3))

        r_q = reshape(q, (nw * nh, ws, ws, hd))
        rel_h = matmul(
            reshape(transpose(r_q, (1, 0, 2, 3)), (ws, nw * nh * ws, hd)),
            Slice(0, 0, ws)(getattr(self, self._rel_pos_h_attr).value()),
        )
        rel_h = reshape(transpose(reshape(rel_h, (ws, nw * nh, ws, ws)), (1, 0, 2, 3)), (nw, nh, ws_sq, ws, 1))
        rel_w = matmul(
            reshape(transpose(r_q, (2, 0, 1, 3)), (ws, nw * nh * ws, hd)),
            Slice(0, 0, ws)(getattr(self, self._rel_pos_w_attr).value()),
        )
        rel_w = reshape(transpose(reshape(rel_w, (ws, nw * nh, ws, ws)), (1, 2, 0, 3)), (nw, nh, ws_sq, 1, ws))
        bias = reshape(add(rel_h, rel_w), (nw, nh, ws_sq, ws_sq))

        scores = add(matmul(mul(q, self.scale), transpose(k, (0, 1, 3, 2))), bias)
        weights = softmax(scores, dim=-1)
        out = matmul(weights, v)
        out = reshape(transpose(reshape(out, (nw, nh, ws, ws, hd)), (0, 2, 3, 1, 4)), (nw, ws, ws, c))
        out = self.proj(out)

        unpart = transpose(reshape(out, (1, nw_h, nw_w, ws, ws, c)), (0, 1, 3, 2, 4, 5))
        unpart = reshape(unpart, (1, hp, wp, c))
        if h_pad > 0 or w_pad > 0:
            return Slice(2, 0, self.grid_size)(Slice(1, 0, self.grid_size)(unpart))
        return unpart

    def _global_attention(self, x: Tensor) -> Tensor:
        h, w = self.grid_size, self.grid_size
        hw = h * w
        nh, hd, c = self.num_heads, self.head_dim, self.embed_dim
        qr = self.global_q_rows
        hc = self.global_head_chunk

        qkv = self.qkv(x)
        q_all = transpose(reshape(Slice(3, 0, c)(qkv), (1, hw, nh, hd)), (0, 2, 1, 3))
        k_all = transpose(reshape(Slice(3, c, 2 * c)(qkv), (1, hw, nh, hd)), (0, 2, 1, 3))
        v_all = transpose(reshape(Slice(3, 2 * c, 3 * c)(qkv), (1, hw, nh, hd)), (0, 2, 1, 3))

        rh_table = getattr(self, self._rel_pos_h_attr).value()
        rw_table = Slice(0, 0, w)(getattr(self, self._rel_pos_w_attr).value())
        head_outputs: list[Tensor] = []
        for h0 in range(0, nh, hc):
            q_h = Slice(1, h0, h0 + hc)(q_all)
            k_h_t = transpose(Slice(1, h0, h0 + hc)(k_all), (0, 1, 3, 2))
            v_h = Slice(1, h0, h0 + hc)(v_all)
            row_outputs: list[Tensor] = []
            for r0 in range(0, h, qr):
                q_sub = Slice(2, r0 * w, (r0 + qr) * w)(q_h)
                rh_sub = Slice(0, r0, r0 + qr)(rh_table)
                r_q = reshape(q_sub, (hc, qr, w, hd))
                rel_h = matmul(
                    reshape(transpose(r_q, (1, 0, 2, 3)), (qr, hc * w, hd)),
                    rh_sub,
                )
                rel_h = reshape(
                    transpose(reshape(rel_h, (qr, hc, w, h)), (1, 0, 2, 3)),
                    (1, hc, qr * w, h, 1),
                )
                rel_w = matmul(
                    reshape(transpose(r_q, (2, 0, 1, 3)), (w, hc * qr, hd)),
                    rw_table,
                )
                rel_w = reshape(
                    transpose(reshape(rel_w, (w, hc, qr, w)), (1, 2, 0, 3)),
                    (1, hc, qr * w, 1, w),
                )
                bias_sub = reshape(add(rel_h, rel_w), (1, hc, qr * w, hw))
                scores = add(matmul(mul(q_sub, self.scale), k_h_t), bias_sub)
                probs = softmax(scores, dim=-1)
                row_outputs.append(matmul(probs, v_h))
            head_outputs.append(concat(row_outputs, dim=2) if len(row_outputs) > 1 else row_outputs[0])

        merged = concat(head_outputs, dim=1) if len(head_outputs) > 1 else head_outputs[0]
        out = reshape(transpose(merged, (0, 2, 1, 3)), (1, h, w, c))
        return self.proj(out)

    def forward(self, x: Tensor) -> Tensor:
        if self.window_size > 0:
            return self._window_attention(x)
        return self._global_attention(x)


class UnlimitedSVGSAMMLP(nn.Module):
    def __init__(self, config: UnlimitedSVGSAMConfig, *, bits: Literal[4, 8] | None = None) -> None:
        self.lin1 = _make_linear(config.embed_dim, config.mlp_dim, bias=True, bits=bits)
        self.lin2 = _make_linear(config.mlp_dim, config.embed_dim, bias=True, bits=bits)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin2(gelu(self.lin1(x)))


class UnlimitedSVGSAMBlock(nn.Model):
    def __init__(
        self,
        config: UnlimitedSVGSAMConfig,
        *,
        grid_size: int,
        window_size: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        self.norm1 = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)
        self.attn = UnlimitedSVGSAMAttention(config, grid_size=grid_size, window_size=window_size, bits=bits)
        self.norm2 = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)
        self.mlp = UnlimitedSVGSAMMLP(config, bits=bits)

    @component
    def forward(self, x: Tensor) -> Tensor:
        x = add(x, self.attn(self.norm1(x)))
        return add(x, self.mlp(self.norm2(x)))


class UnlimitedSVGSAMNeck(nn.Model):
    def __init__(self, config: UnlimitedSVGSAMConfig) -> None:
        c_in = config.embed_dim
        c_out = config.out_chans
        self.neck0 = nn.Conv2d(c_in, c_out, kernel_size=1, bias=False, precision=None)
        self.neck1 = nn.LayerNorm(c_out, eps=config.layer_norm_eps)
        self.neck2 = nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False, precision=None)
        self.neck3 = nn.LayerNorm(c_out, eps=config.layer_norm_eps)
        self.net2 = nn.Conv2d(
            c_out, config.net2_channels, kernel_size=3, stride=2, padding=1, bias=False, precision=None
        )
        self.net3 = nn.Conv2d(
            config.net2_channels, config.net3_channels, kernel_size=3, stride=2, padding=1, bias=False, precision=None
        )
        self.set_checkpoint_bindings(
            {
                "neck0.weight": CheckpointBinding("model.sam_model.neck.0.weight", absolute=True),
                "neck1.weight": CheckpointBinding("model.sam_model.neck.1.weight", absolute=True),
                "neck1.bias": CheckpointBinding("model.sam_model.neck.1.bias", absolute=True),
                "neck2.weight": CheckpointBinding("model.sam_model.neck.2.weight", absolute=True),
                "neck3.weight": CheckpointBinding("model.sam_model.neck.3.weight", absolute=True),
                "neck3.bias": CheckpointBinding("model.sam_model.neck.3.bias", absolute=True),
                "net2.weight": CheckpointBinding("model.sam_model.net_2.weight", absolute=True),
                "net3.weight": CheckpointBinding("model.sam_model.net_3.weight", absolute=True),
            }
        )

    @component(checkpoint="")
    def forward(self, x: Tensor) -> Tensor:
        h = transpose(x, (0, 3, 1, 2))
        h = transpose(self.neck1(transpose(self.neck0(h), (0, 2, 3, 1))), (0, 3, 1, 2))
        h = transpose(self.neck3(transpose(self.neck2(h), (0, 2, 3, 1))), (0, 3, 1, 2))
        return self.net3(self.net2(h))


class UnlimitedSVGSAMModel(nn.Module):
    def __init__(
        self,
        config: UnlimitedSVGSAMConfig,
        *,
        image_size: int,
        bits: Literal[4, 8] | None = None,
    ) -> None:
        grid_size = image_size // config.patch_size
        global_set = set(config.global_attn_indexes)
        self.stem = UnlimitedSVGSAMStem(config, image_size=image_size)
        self.blocks = nn.ModuleList(
            (
                UnlimitedSVGSAMBlock(
                    config,
                    grid_size=grid_size,
                    window_size=0 if idx in global_set else config.window_size,
                    bits=bits,
                )
                for idx in range(config.depth)
            ),
            checkpoint="model.sam_model.blocks",
        )
        self.neck = UnlimitedSVGSAMNeck(config)

    @program
    def forward(self, pixel_values: Tensor) -> dict[str, Tensor]:
        x = self.stem(pixel_values)
        for block in self.blocks:
            x = block(x)
        return {"sam_features": self.neck(x)}


@dataclass(frozen=True)
class UnlimitedSVGSAMBuild:
    program: tir.Program
    registry: BindingRegistry


@dataclass(frozen=True)
class UnlimitedSVGSAMGraph:
    config: UnlimitedSVGSAMConfig
    image_size: int
    bits: Literal[4, 8] | None = None

    @cached_property
    def model(self) -> UnlimitedSVGSAMModel:
        self.config.validate(image_size=self.image_size)
        return UnlimitedSVGSAMModel(self.config, image_size=self.image_size, bits=self.bits)

    @cached_property
    def definition(self) -> ProgramDefinition:
        pixel_values = tir.TensorSpec((1, 3, self.image_size, self.image_size))
        return define(self.model, pixel_values)

    def build(self) -> UnlimitedSVGSAMBuild:
        return UnlimitedSVGSAMBuild(self.definition.program, self.definition.weight_registry)
