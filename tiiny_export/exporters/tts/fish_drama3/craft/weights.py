"""Drama 3 backbone, Codebook-MTP and codec weight bindings and derived constants."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional

from tiiny_craft import CheckpointBinding, TensorTransform, quantize_ssfp_linear
from tiiny_craft.weights.registry import BindingRegistry, QuantizationWeight
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver

from ..specs import NUM_CODEBOOKS, resolve_codec_path


if TYPE_CHECKING:
    from .graph import Drama3Graph
    from .model import Drama3Config
    from .specs import CodebookMTPConfig


_BLOCK = 128
_EXPERT = re.compile(r"model\.language_model\.layers\.\d+\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight")


def expert_bindings(num_experts: int) -> dict[str, CheckpointBinding]:
    """Bindings for nn.MoE under model.language_model.layers.<layer>.mlp.experts."""
    return {
        f"{proj}.weight": CheckpointBinding(
            tuple(f"{index}.{proj}_proj.weight" for index in range(num_experts)),
            transforms=(TensorTransform.stack(),),
        )
        for proj in ("gate", "up", "down")
    }


def dequantize_fp8_blocks(weight: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Restore one [out, in] projection using one FP32 multiplier per 128x128 block."""
    if weight.dtype != torch.float8_e4m3fn or scale_inv.dtype != torch.float32:
        raise TypeError(f"expected E4M3FN weight and FP32 weight_scale_inv, got {weight.dtype} and {scale_inv.dtype}")
    if weight.ndim != 2 or any(dim == 0 or dim % _BLOCK for dim in weight.shape):
        raise ValueError(f"expected positive dimensions divisible by {_BLOCK}, got {tuple(weight.shape)}")
    rows, cols = (dim // _BLOCK for dim in weight.shape)
    if scale_inv.shape != (rows, cols):
        raise ValueError(f"expected weight_scale_inv shape {(rows, cols)}, got {tuple(scale_inv.shape)}")
    if not torch.isfinite(scale_inv).all() or (scale_inv < 0).any():
        raise ValueError("weight_scale_inv must be finite and nonnegative")
    blocks = weight.reshape(rows, _BLOCK, cols, _BLOCK).float()
    blocks.mul_(scale_inv[:, None, :, None])
    return blocks.reshape(weight.shape)


class Drama3WeightResolver(CraftWeightResolver):
    """Stream separate routed experts. Shared experts and dense parameters use the normal reader."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        cache_size: int = 2,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__(model_dir, registry, cache_size=cache_size, cache_dir=cache_dir)

    def source_fingerprint(self, name: str) -> str:
        source = super().source_fingerprint(name)
        if not _EXPERT.fullmatch(name):
            return source
        scale = super().source_fingerprint(name + "_scale_inv")
        return hashlib.sha256(f"drama3_e4m3fn_v1:{_BLOCK}:{source}:{scale}".encode()).hexdigest()

    def source_tensor_meta(self, name: str) -> tuple[str | None, str, list[int], str] | None:
        # A raw view of just the FP8 bytes would bypass the block scales.
        if _EXPERT.fullmatch(name):
            return None
        return super().source_tensor_meta(name)

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        if _EXPERT.fullmatch(name):
            return self._read_expert(name)
        return super()._read_tensor(name)

    def _read_expert(self, name: str) -> torch.Tensor:
        weight = super()._read_tensor(name)
        if weight is None:
            raise KeyError(name)
        scale = super()._read_tensor(name + "_scale_inv")
        if scale is None:
            raise KeyError(name + "_scale_inv")
        try:
            return dequantize_fp8_blocks(weight, scale)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"{name}: {exc}") from exc

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        # WeightStore and read_logical evaluate the stack on the floating-point values.
        if not _EXPERT.fullmatch(name):
            return super()._read(name, cache=cache)
        return self._read_expert(name).numpy()

    def _quantize_payload(self, group: QuantizationWeight) -> tuple[np.ndarray, np.ndarray]:
        if group.kind != "experts":
            return super()._quantize_payload(group)
        binding = group.source.checkpoint_binding
        if binding is None or binding.transforms != (TensorTransform.stack(),):
            raise ValueError(f"{group.source.name}: expected separate Drama 3 expert bindings")
        if len(binding.sources) != group.experts:
            raise ValueError(f"{group.source.name}: expected {group.experts} experts, got {len(binding.sources)}")

        # Avoid materializing a floating-point stack of all 256 experts.
        mantissa = np.empty(group.mantissa.shape, dtype=group.mantissa.dtype)
        scale = np.empty(group.scale.shape, dtype=group.scale.dtype)
        for index, key in enumerate(binding.sources):
            if not _EXPERT.fullmatch(key):
                raise ValueError(f"unexpected Drama 3 expert key: {key}")
            projection = self._read_as(key, group.source.dtype)
            if projection.shape != group.source.shape[1:]:
                raise ValueError(f"{key}: expected {group.source.shape[1:]}, got {projection.shape}")
            payload = quantize_ssfp_linear(projection, bits=group.bits)
            mantissa[index] = payload.mantissa
            scale[index] = payload.scale
        return mantissa, scale


@dataclass(frozen=True)
class RopeTable:
    config: Drama3Config | CodebookMTPConfig
    length: int
    component: str

    def build(self) -> np.ndarray:
        c = self.config
        half = c.rotary_dim // 2
        inv_freq = 1.0 / (c.rope_theta ** (np.arange(0, half, dtype=np.float32) / half))
        positions = np.arange(self.length, dtype=np.float32)
        freqs = np.outer(positions, inv_freq)
        emb = np.concatenate((freqs, freqs), axis=-1)
        value = np.cos(emb) if self.component == "cos" else np.sin(emb)
        # DerivedConstant casts to FP16 only for the device. Keep the reference table in FP32.
        return np.ascontiguousarray(value)


@dataclass(frozen=True, eq=False)
class _ArrayBuilder:
    _value: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "_value", np.ascontiguousarray(self._value))

    def build(self) -> np.ndarray:
        return self._value


def _constant(value: np.ndarray) -> _ArrayBuilder:
    return _ArrayBuilder(value)


@dataclass(frozen=True)
class ActivationTable:
    """Qwen3.5 activation tables in the native LUT endpoint order."""

    _CUTS = {
        "silu": (
            -20.359375,
            -17.0,
            -4.21484375,
            -0.25830078125,
            -0.0081329345703125,
            -0.0003147125244140625,
            0.00749969482421875,
            0.4765625,
            5.359375,
            133.375,
            65504.0,
        ),
        "sigmoid": (
            -65504.0,
            -19.5625,
            -10.4453125,
            -7.62890625,
            -6.3203125,
            -4.59375,
            -2.890625,
            -1.2880859375,
            2.068359375,
            8.6484375,
            65504.0,
        ),
        "softplus": (
            -65504.0,
            -19.5625,
            -10.4453125,
            -7.62890625,
            -6.31640625,
            -4.58984375,
            -2.8828125,
            -1.0712890625,
            0.921875,
            5.5234375,
            65504.0,
        ),
        "exp": (
            -17.609375,
            -15.1484375,
            -7.984375,
            -4.640625,
            -2.265625,
            -0.265625,
            1.7333984375,
            3.708984375,
            7.10546875,
            10.9296875,
            11.0859375,
        ),
    }

    kind: str

    def __post_init__(self) -> None:
        if self.kind not in self._CUTS:
            raise ValueError(f"unsupported Drama 3 activation: {self.kind}")

    def build(self) -> np.ndarray:
        cuts = torch.tensor(self._CUTS[self.kind], dtype=torch.float32, device="cpu")
        samples = torch.cat(
            [
                *(
                    torch.linspace(start, end, 33, dtype=torch.float32, device="cpu")[:-1]
                    for start, end in zip(cuts[1:9], cuts[2:10])
                ),
                cuts[[9, 10, 0]],
            ]
        )
        operation = {
            "silu": functional.silu,
            "sigmoid": torch.sigmoid,
            "softplus": functional.softplus,
            "exp": torch.exp,
        }[self.kind]
        values = operation(samples).clamp(-65504, 65504).to(torch.float16)
        scales = torch.tensor([1] + [32] * 8 + [1], dtype=torch.float32, device="cpu") / cuts.diff()
        scales = scales.clamp(2**-16, 2**15).to(torch.float16)
        return torch.cat((values, scales, cuts.to(torch.float16))).numpy()


def mtp_attention_bindings(config: CodebookMTPConfig) -> dict[str, CheckpointBinding]:
    """Map Fish [all Q, all gates, K, V] to the backbone's per-head [Q, gate] and separate K/V."""
    dim, rotary = config.head_dim, config.rotary_dim
    q_width = config.num_attention_heads * dim
    kv_width = config.num_key_value_heads * dim
    # Convert only the rotated channels of Q and K to half-rotate order. Their dot product
    # is invariant under this common permutation. Gate, V and the remaining channels stay in order.
    order = (*range(0, rotary, 2), *range(1, rotary, 2), *range(rotary, dim))
    qg_rows = []
    for offset in range(0, q_width, dim):
        qg_rows.extend(offset + i for i in order)
        qg_rows.extend(range(q_width + offset, q_width + offset + dim))
    k_rows = tuple(2 * q_width + offset + i for offset in range(0, kv_width, dim) for i in order)
    norm = (TensorTransform.take(axis=0, indices=order), TensorTransform.add(1))
    return {
        "q_proj.weight": CheckpointBinding(
            "wqkv.weight", transforms=(TensorTransform.take(axis=0, indices=tuple(qg_rows)),)
        ),
        "k_proj.weight": CheckpointBinding("wqkv.weight", transforms=(TensorTransform.take(axis=0, indices=k_rows),)),
        "v_proj.weight": CheckpointBinding(
            "wqkv.weight", transforms=(TensorTransform.narrow(axis=0, start=2 * q_width + kv_width, length=kv_width),)
        ),
        "o_proj.weight": CheckpointBinding("wo.weight"),
        "q_norm.weight": CheckpointBinding("q_norm.weight", transforms=norm),
        "k_norm.weight": CheckpointBinding("k_norm.weight", transforms=norm),
    }


def register_rope(config: Drama3Config | CodebookMTPConfig, length: int, registry: BindingRegistry) -> None:
    for kind in ("cos", "sin"):
        registry.register_constant(
            f"model.rotary.{kind}",
            shape=(length, config.rotary_dim),
            dtype="float16",
            builder=RopeTable(config, length, kind),
        )


def register_constants(graph: Drama3Graph, registry: BindingRegistry) -> None:
    config: Drama3Config = graph.config
    for kind in ("silu", "sigmoid", "softplus"):
        registry.register_constant(
            f"model.activation.{kind}",
            shape=(280,),
            dtype="float16",
            builder=ActivationTable(kind),
        )
    if graph.sequence_length != 1:
        registry.register_constant(
            "model.activation.exp",
            shape=(280,),
            dtype="float16",
            builder=ActivationTable("exp"),
        )

    register_rope(config, graph.context_length, registry)
    if graph.sequence_length > 1:
        # SSFP can represent a binary prefix-sum matrix exactly. The generic W4 scale
        # rounds 1/7 to FP16, biasing every cumulative decay in a 64-token chunk.
        mantissa = np.triu(np.ones((1, 64, 64), dtype=np.int8))  # [Ci/64, Ci%64, Co]
        scale = np.ones((1, 1, 64), dtype=np.float16)
        for field, value in (("mantissa", mantissa), ("scale", scale)):
            registry.register_constant(
                f"model.gdn.cumsum.{field}",
                shape=value.shape,
                dtype=str(value.dtype),
                builder=_constant(value),
            )
        registry.register_constant(
            "model.gdn.mask_incl",
            shape=(64, 64),
            dtype="float16",
            builder=_constant(np.tril(np.ones((64, 64), dtype=np.float16))),
        )
        registry.register_constant(
            "model.gdn.mask_strict",
            shape=(64, 64),
            dtype="float16",
            builder=_constant(np.tril(np.ones((64, 64), dtype=np.float16), -1)),
        )
        eye_count = config.linear_num_value_heads * (graph.sequence_length // 64) * 8
        eye = np.tile(np.eye(8, dtype=np.float16), (eye_count, 1, 1))
        registry.register_constant("model.gdn.eye8", shape=(eye_count, 8, 8), dtype="float16", builder=_constant(eye))
    # Convert RMSNorm to L2 normalization, folding the additional 1/sqrt(dk) into Q.
    dk = config.linear_key_head_dim
    for name, gain in (("query_gain", 1 / dk), ("key_gain", 1 / np.sqrt(dk))):
        registry.register_constant(
            f"model.gdn.{name}", shape=(dk,), dtype="float16", builder=_constant(np.full(dk, gain, dtype=np.float32))
        )
    registry.register_constant(
        "model.gdn.minus_one", shape=(1,), dtype="float16", builder=_constant(np.array([-1.0], dtype=np.float16))
    )


# Codec rotary tables, packed projections and checkpoint resolution.
@dataclass(frozen=True)
class CodecRopeTable:
    length: int
    head_dim: int
    rope_base: float
    sine: bool

    def build(self) -> np.ndarray:
        inv_freq = 1.0 / (self.rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        phase = torch.outer(torch.arange(self.length, dtype=torch.float32), inv_freq)
        # Fish rounds the adjacent-pair table to BF16 before applying RoPE.
        values = (phase.sin() if self.sine else phase.cos()).to(torch.bfloat16).half()
        return torch.cat((values, values), dim=-1).numpy()


def wqkv_rotary_transform(n_head: int, n_local_heads: int, head_dim: int) -> TensorTransform:
    """Convert Q/K to half-rotate layout without changing V or splitting the packed projection."""
    qk_dim = (n_head + n_local_heads) * head_dim
    qk = np.arange(qk_dim).reshape(-1, head_dim // 2, 2).transpose(0, 2, 1)
    v = range(qk_dim, qk_dim + n_local_heads * head_dim)
    return TensorTransform.take(axis=0, indices=(*qk.reshape(-1).tolist(), *v))


class Drama3CodecWeightResolver(CraftWeightResolver):
    """Resolve both directions of the neural codec exclusively from codec.pth."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        codec_path: str | Path | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        root = Path(model_dir).resolve()
        self.codec_path = Path(codec_path).resolve() if codec_path is not None else resolve_codec_path(root)
        super().__init__(root, registry, cache_dir=cache_dir)

    def _load_index(self) -> dict[str, str]:
        return {}

    def _checkpoint_location(self, name: str) -> tuple[Path, str]:
        return self.codec_path, name

    def source_tensor_meta(self, name: str) -> None:
        # The safetensors header fast path cannot describe a PyTorch archive or fused parameters.
        return None

    @cached_property
    def _state(self) -> dict[str, torch.Tensor]:
        checkpoint = torch.load(self.codec_path, map_location="cpu", weights_only=True, mmap=True)
        state = checkpoint.get("state_dict", checkpoint)
        if any("generator." in key for key in state):
            state = {key.split("generator.", 1)[1]: value for key, value in state.items() if "generator." in key}
        return state

    def _raw_array(self, name: str) -> np.ndarray:
        return self._state[name].detach().float().contiguous().numpy()

    @staticmethod
    def _compute_safe_beta(alpha: np.ndarray) -> np.ndarray:
        """Compute finite denominator whose reciprocal matches ``(alpha + 1e-9).reciprocal()`` in FP16."""
        denom = alpha.astype(np.float32, copy=False) + np.float32(1e-9)
        min_abs = np.float32(1.0 / 65504.0)
        sign = np.where(denom < 0, np.float32(-1.0), np.float32(1.0))
        safe_beta = np.where(np.abs(denom) < min_abs, sign * min_abs, denom)
        return np.ascontiguousarray(safe_beta.astype(np.float32))

    @staticmethod
    def _fuse_weight_norm(weight_g: np.ndarray, weight_v: np.ndarray) -> np.ndarray:
        """Replicate ``torch.nn.utils.weight_norm`` (``dim=0``) in FP32."""
        g = weight_g.astype(np.float32, copy=False)
        v = weight_v.astype(np.float32, copy=False)
        axes = tuple(range(1, v.ndim))
        norm = np.sqrt(np.sum(v * v, axis=axes, keepdims=True))
        return np.ascontiguousarray(v * (g / np.maximum(norm, np.float32(1e-12))))

    def _weight(self, module: str) -> np.ndarray:
        """Accept plain weights and both PyTorch weight_norm naming schemes."""
        key = f"{module}.weight"
        if key in self._state:
            return self._raw_array(key)
        if key + "_g" in self._state:
            return self._fuse_weight_norm(self._raw_array(key + "_g"), self._raw_array(key + "_v"))
        prefix = f"{module}.parametrizations.weight"
        return self._fuse_weight_norm(self._raw_array(prefix + ".original0"), self._raw_array(prefix + ".original1"))

    @staticmethod
    def _quantizer(index: int) -> str:
        if not 0 <= index < NUM_CODEBOOKS:
            raise ValueError(f"Unknown Drama 3 codebook {index}")
        if index == 0:
            return "quantizer.semantic_quantizer.quantizers.0"
        return f"quantizer.quantizer.quantizers.{index - 1}"

    def _project_codebook(self, index: int) -> np.ndarray:
        """Fold each independent 8-to-1024 DAC output projection into its embedding lookup."""
        source = self._quantizer(index)
        book = self._raw_array(f"{source}.codebook.weight")
        weight = self._weight(f"{source}.out_proj")
        bias = self._raw_array(f"{source}.out_proj.bias")
        return np.ascontiguousarray(book @ weight[:, :, 0].T + bias)

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        if name.startswith("quantizer.projected_codebooks."):
            return self._project_codebook(int(name.split(".")[2]))
        if name.startswith("quantizer.normalized_codebooks."):
            source = self._quantizer(int(name.split(".")[2]))
            book = self._raw_array(f"{source}.codebook.weight")
            norms = np.linalg.norm(book, axis=1, keepdims=True)
            return np.ascontiguousarray(book / np.maximum(norms, np.float32(1e-12)))
        if name.endswith(".in_proj.weight"):
            weight = self._weight(name.removesuffix(".weight"))
            return np.ascontiguousarray(weight[:, :, 0])
        if name.endswith(".beta"):
            return self._compute_safe_beta(self._raw_array(name.removesuffix(".beta") + ".alpha"))
        if name.endswith(".conv.weight"):
            return self._weight(name.removesuffix(".weight"))
        return self._raw_array(name)

    def source_fingerprint(self, name: str) -> str:
        # Include both the codebook and its projection, or both weight_norm factors, via the fused value.
        value = self._read(name, cache=False)
        digest = hashlib.sha256(f"{name}:{value.shape}:{value.dtype}".encode())
        digest.update(memoryview(value).cast("B"))
        return digest.hexdigest()
