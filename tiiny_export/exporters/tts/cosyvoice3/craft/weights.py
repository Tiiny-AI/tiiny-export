"""PyTorch ``.pt`` weight resolvers and virtual transforms for CosyVoice3 Craft export."""

from __future__ import annotations

import hashlib
import re
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tiiny_craft.weights.registry import BindingRegistry
from tiiny_export.exporters.common.craft.weights import CraftWeightResolver

from .config import CosyVoice3FlowCraftConfig, CosyVoice3LanguageCraftConfig, euler_schedule


def timestep_features(times: torch.Tensor) -> torch.Tensor:
    frequency = torch.exp(torch.arange(128, dtype=torch.float32, device=times.device) * (-np.log(10000) / 127))
    phase = times.float()[:, None] * 1000 * frequency[None]
    return torch.cat((phase.sin(), phase.cos()), dim=-1)


_LANG_PROJECTION = re.compile(r"(llm\.model\.model\.layers\.\d+\.self_attn\.)([qk])_proj\.(weight|bias)")
_K_BIAS_TARGET = 4.0
_LANG_HEAD_KEY = "craft.cosyvoice3.padded_lm_head.weight"
_FLOW_QK_PREFIX = "craft.cosyvoice3.flow_qk."
_FLOW_ADALN_PREFIX = "craft.cosyvoice3.flow_adaln."
_FLOW_FINAL_ADALN_PREFIX = "craft.cosyvoice3.flow_final_adaln."
_HIFT_WN_PREFIX = "craft.cosyvoice3.hift_wn."
_HIFT_UP_PREFIX = "craft.cosyvoice3.hift_upsample."
_HIFT_SNAKE_PREFIX = "craft.cosyvoice3.hift_snake."


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.detach().cpu()
    if arr.dtype == torch.bfloat16:
        arr = arr.float()
    return np.ascontiguousarray(arr.numpy())


class _PtCheckpointWeightResolver(CraftWeightResolver):
    """Base resolver backed by a single ``torch.load`` PyTorch checkpoint."""

    def __init__(
        self,
        model_dir: str | Path,
        checkpoint_filename: str,
        registry: BindingRegistry,
        *,
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        self._pt_path = Path(model_dir).resolve() / checkpoint_filename
        if not self._pt_path.is_file():
            raise FileNotFoundError(f"CosyVoice3 checkpoint not found: {self._pt_path}")
        self._pt_lock = threading.Lock()
        self._pt_state: dict[str, torch.Tensor] | None = None
        stat = self._pt_path.stat()
        self._file_stamp = f"{self._pt_path.name}:{stat.st_size}:{stat.st_mtime_ns}"
        super().__init__(model_dir, registry, cache_size=cache_size, cache_dir=cache_dir)

    def _state(self) -> dict[str, torch.Tensor]:
        with self._pt_lock:
            if self._pt_state is None:
                loaded = torch.load(str(self._pt_path), weights_only=True, mmap=True, map_location="cpu")
                if not isinstance(loaded, dict):
                    raise TypeError(f"Expected dict state in {self._pt_path}, got {type(loaded)!r}")
                self._pt_state = loaded
            return self._pt_state

    def _has_pt_key(self, name: str) -> bool:
        return name in self._state()

    def _read_pt(self, name: str) -> torch.Tensor:
        state = self._state()
        if name not in state:
            raise FileNotFoundError(f"checkpoint tensor {name!r} not found in {self._pt_path}")
        return state[name]

    def _fp_pt(self, name: str) -> str:
        tensor = self._read_pt(name)
        shape = list(tensor.shape)
        return hashlib.sha256(f"{self._file_stamp}:{name}:{shape}:{tensor.dtype}".encode()).hexdigest()

    def source_tensor_meta(self, name: str) -> tuple[str | None, str, list[int], str] | None:
        del name
        return None

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        return self._read_pt(name).contiguous()

    def _read(self, name: str, *, cache: bool = True) -> np.ndarray:
        del cache
        tensor = self._read_tensor(name)
        if tensor is None:
            raise FileNotFoundError(f"checkpoint tensor {name!r} not found in {self._pt_path}")
        return _to_numpy(tensor)

    def source_fingerprint(self, name: str) -> str:
        return self._fp_pt(name)


class CosyVoice3LanguageWeightResolver(_PtCheckpointWeightResolver):
    """Resolve ``llm.rl.pt`` weights and zero-pad ``llm_decoder.weight`` to 64 alignment."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        padded_vocab_size: int = 6784,
        balance_qk: CosyVoice3LanguageCraftConfig | None = None,
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.padded_vocab_size = int(padded_vocab_size)
        self.balance_qk = balance_qk
        super().__init__(model_dir, "llm.rl.pt", registry, cache_size=cache_size, cache_dir=cache_dir)

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        if name == _LANG_HEAD_KEY:
            source = self._read_pt("llm_decoder.weight")
            out = torch.zeros((self.padded_vocab_size, source.shape[1]), dtype=source.dtype)
            out[: source.shape[0]].copy_(source)
            return out.contiguous()
        tensor = self._read_pt(name).contiguous()
        cfg = self.balance_qk
        match = _LANG_PROJECTION.fullmatch(name)
        if cfg is None or match is None:
            return tensor
        # Equal binary scales on each rotary pair survive RoPE. Repeat the inverse key scale
        # on all query heads in that group to keep the original dot products.
        bias = self._read_pt(match[1] + "k_proj.bias")
        peaks = bias.float().reshape(cfg.num_key_value_heads, 2, cfg.head_dim // 2).abs().amax(dim=1)
        powers = (peaks / _K_BIAS_TARGET).clamp_min(1).log2().round().clamp_max(6)
        scale = powers.exp2().repeat(1, 2)
        if match[2] == "q":
            scale = scale.repeat_interleave(cfg.num_attention_heads // cfg.num_key_value_heads, dim=0)
        else:
            scale = scale.reciprocal()
        scale = scale.reshape(-1, 1) if match[3] == "weight" else scale.flatten()
        return (tensor.float() * scale).to(tensor.dtype)

    def source_fingerprint(self, name: str) -> str:
        if name == _LANG_HEAD_KEY:
            base = self._fp_pt("llm_decoder.weight")
            return hashlib.sha256(f"pad_head:{self.padded_vocab_size}:{base}".encode()).hexdigest()
        source = self._fp_pt(name)
        cfg = self.balance_qk
        match = _LANG_PROJECTION.fullmatch(name)
        if cfg is None or match is None:
            return source
        layout = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
        bias = self._fp_pt(match[1] + "k_proj.bias")
        return hashlib.sha256(f"cosy_qk_v1:{layout}:{_K_BIAS_TARGET}:{source}:{bias}".encode()).hexdigest()


class CosyVoice3FlowWeightResolver(_PtCheckpointWeightResolver):
    """Resolve ``flow.pt`` estimator weights, head-0 RoPE permutation, and folded Euler AdaLN constants."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        flow_config: CosyVoice3FlowCraftConfig,
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.flow_config = flow_config
        self._schedule = euler_schedule(flow_config.num_steps)
        super().__init__(model_dir, "flow.pt", registry, cache_size=cache_size, cache_dir=cache_dir)

    def _est_key(self, raw_key: str) -> str:
        prefixed = f"decoder.estimator.{raw_key}"
        return prefixed if self._has_pt_key(prefixed) else raw_key

    def _fp_est(self, raw_key: str) -> str:
        return self._fp_pt(self._est_key(raw_key))

    def _read_est(self, raw_key: str) -> torch.Tensor:
        return self._read_pt(self._est_key(raw_key))

    def _step_time_vec(self, step_idx: int) -> torch.Tensor:
        t_val = float(self._schedule[step_idx][0])
        emb = timestep_features(torch.full((1,), t_val, dtype=torch.float32))
        w0 = self._read_est("time_embed.time_mlp.0.weight").float()
        b0 = self._read_est("time_embed.time_mlp.0.bias").float()
        w2 = self._read_est("time_embed.time_mlp.2.weight").float()
        b2 = self._read_est("time_embed.time_mlp.2.bias").float()
        h = F.silu(F.linear(emb, w0, b0))
        return F.linear(h, w2, b2)

    def _projected_bias(self, layer: str, role: str, shift: torch.Tensor) -> torch.Tensor:
        """Fold the per-step AdaLN shift before quantization and center non-rotary keys."""
        prefix = f"transformer_blocks.{layer}.attn.{role}"
        weight = self._read_est(prefix + ".weight")
        bias = self._read_est(prefix + ".bias")
        effective = weight.double() @ shift.double() + bias.double()
        if role == "to_v":
            return effective.float()
        d = self.flow_config.dim_head
        # All heads except 0 have identity RoPE. The constant K term cancels in softmax.
        if role == "to_k":
            effective[d:] = 0
        effective[:d] = torch.cat((effective[:d:2], effective[1:d:2]))
        return (effective / float(self.flow_config.attn_qk_scale) ** 0.5).float().contiguous()

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        if name.startswith(_FLOW_QK_PREFIX):
            # craft.cosyvoice3.flow_qk.<layer>|<to_q|to_k>|<weight|bias>
            layer_str, role, field = name[len(_FLOW_QK_PREFIX) :].split("|")
            raw = self._read_est(f"transformer_blocks.{layer_str}.attn.{role}.{field}")
            d = self.flow_config.dim_head
            inner = self.flow_config.inner_dim
            order = torch.cat(
                (torch.arange(0, d, 2), torch.arange(1, d, 2), torch.arange(d, inner)),
                dim=0,
            )
            out = raw.index_select(0, order)
            qk_scale = float(self.flow_config.attn_qk_scale) ** 0.5
            if qk_scale != 1.0:
                out = (out.float() / qk_scale).to(raw.dtype)
            return out.contiguous()

        if name.startswith(_FLOW_ADALN_PREFIX):
            # craft.cosyvoice3.flow_adaln.<step>.<layer>|<field>
            loc, field = name[len(_FLOW_ADALN_PREFIX) :].split("|")
            step_str, layer_str = loc.split(".")
            step_idx = int(step_str)
            time_vec = self._step_time_vec(step_idx)
            w = self._read_est(f"transformer_blocks.{layer_str}.attn_norm.linear.weight").float()
            b = self._read_est(f"transformer_blocks.{layer_str}.attn_norm.linear.bias").float()
            emb = F.linear(F.silu(time_vec), w, b)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = emb[0].chunk(6, dim=0)
            if field in ("to_q_bias", "to_k_bias", "to_v_bias"):
                return self._projected_bias(layer_str, field.removesuffix("_bias"), shift_msa)
            if field == "msa_w":
                return (1.0 + scale_msa).contiguous()
            if field == "msa_b":
                return shift_msa.contiguous()
            if field == "gate_msa":
                return gate_msa.reshape(1, 1, -1).contiguous()
            if field == "mlp_w":
                return (1.0 + scale_mlp).contiguous()
            if field == "mlp_b":
                return shift_mlp.contiguous()
            if field == "gate_mlp":
                return gate_mlp.reshape(1, 1, -1).contiguous()
            raise KeyError(f"Unknown Flow AdaLN field {field!r}")

        if name.startswith(_FLOW_FINAL_ADALN_PREFIX):
            # craft.cosyvoice3.flow_final_adaln.<step>|<w|b>
            step_str, field = name[len(_FLOW_FINAL_ADALN_PREFIX) :].split("|")
            time_vec = self._step_time_vec(int(step_str))
            w = self._read_est("norm_out.linear.weight").float()
            b = self._read_est("norm_out.linear.bias").float()
            emb = F.linear(F.silu(time_vec), w, b)
            scale, shift = emb[0].chunk(2, dim=0)
            if field == "w":
                return (1.0 + scale).contiguous()
            if field == "b":
                return shift.contiguous()
            raise KeyError(f"Unknown Flow final AdaLN field {field!r}")

        return self._read_est(name).contiguous()

    def source_fingerprint(self, name: str) -> str:
        if name.startswith(_FLOW_QK_PREFIX):
            layer_str, role, field = name[len(_FLOW_QK_PREFIX) :].split("|")
            base = self._fp_est(f"transformer_blocks.{layer_str}.attn.{role}.{field}")
            return hashlib.sha256(
                f"flow_qk:{self.flow_config.dim_head}:{self.flow_config.attn_qk_scale}:{base}".encode()
            ).hexdigest()

        if name.startswith((_FLOW_ADALN_PREFIX, _FLOW_FINAL_ADALN_PREFIX)):
            time_fps = ":".join(
                self._fp_est(f"time_embed.time_mlp.{i}.{p}") for i in (0, 2) for p in ("weight", "bias")
            )
            if name.startswith(_FLOW_ADALN_PREFIX):
                loc, field = name[len(_FLOW_ADALN_PREFIX) :].split("|")
                step_str, layer_str = loc.split(".")
                t_val = self._schedule[int(step_str)][0]
                lw = self._fp_est(f"transformer_blocks.{layer_str}.attn_norm.linear.weight")
                lb = self._fp_est(f"transformer_blocks.{layer_str}.attn_norm.linear.bias")
                if field in ("to_q_bias", "to_k_bias", "to_v_bias"):
                    prefix = f"transformer_blocks.{layer_str}.attn.{field.removesuffix('_bias')}"
                    pw = self._fp_est(prefix + ".weight")
                    pb = self._fp_est(prefix + ".bias")
                    cfg = self.flow_config
                    key = (
                        f"flow_center_v1:{t_val}:{field}:{time_fps}:{lw}:{lb}:{pw}:{pb}:"
                        f"{cfg.dim_head}:{cfg.attn_qk_scale}"
                    )
                    return hashlib.sha256(key.encode()).hexdigest()
                return hashlib.sha256(f"adaln:{t_val}:{field}:{time_fps}:{lw}:{lb}".encode()).hexdigest()
            step_str, field = name[len(_FLOW_FINAL_ADALN_PREFIX) :].split("|")
            t_val = self._schedule[int(step_str)][0]
            lw = self._fp_est("norm_out.linear.weight")
            lb = self._fp_est("norm_out.linear.bias")
            return hashlib.sha256(f"final_adaln:{t_val}:{field}:{time_fps}:{lw}:{lb}".encode()).hexdigest()

        return self._fp_est(name)


class CosyVoice3HiFTWeightResolver(_PtCheckpointWeightResolver):
    """Resolve ``hift.pt`` weight-norm convolutions (folded to 4D Conv2d) and Snake constants."""

    def __init__(
        self,
        model_dir: str | Path,
        registry: BindingRegistry,
        *,
        cache_size: int = 64,
        cache_dir: str | Path | None = None,
    ) -> None:
        super().__init__(model_dir, "hift.pt", registry, cache_size=cache_size, cache_dir=cache_dir)

    def _resolve_wn(self, prefix: str) -> torch.Tensor:
        orig0 = f"{prefix}.parametrizations.weight.original0"
        orig1 = f"{prefix}.parametrizations.weight.original1"
        if self._has_pt_key(orig0) and self._has_pt_key(orig1):
            g = self._read_pt(orig0).float()
            v = self._read_pt(orig1).float()
            return torch._weight_norm(v, g, dim=0)
        wg = f"{prefix}.weight_g"
        wv = f"{prefix}.weight_v"
        if self._has_pt_key(wg) and self._has_pt_key(wv):
            g = self._read_pt(wg).float()
            v = self._read_pt(wv).float()
            return torch._weight_norm(v, g, dim=0)
        return self._read_pt(f"{prefix}.weight").float()

    @staticmethod
    def _fold_upsample(weight: torch.Tensor, rate: int) -> torch.Tensor:
        """Sum causal kernel taps that read the same sample after nearest upsampling."""
        out_c, in_c, width = weight.shape
        history = (width - 1 + rate - 1) // rate
        # Source index for phase p and tap k is floor((p + k - width + 1) / rate).
        taps = torch.arange(width)[None, :] + torch.arange(rate)[:, None] - (width - 1)
        columns = taps.div(rate, rounding_mode="floor") + history
        groups = F.one_hot(columns, history + 1).double()
        folded = weight.double().reshape(-1, width) @ groups.permute(1, 0, 2).reshape(width, -1)
        # NHWC can flatten the input frame and phase directly when each phase holds all channels.
        folded = folded.reshape(out_c, in_c, rate, history + 1).permute(2, 0, 1, 3)
        return folded.reshape(out_c * rate, in_c, 1, history + 1).float().contiguous()

    def _fp_wn(self, prefix: str) -> str:
        orig0 = f"{prefix}.parametrizations.weight.original0"
        orig1 = f"{prefix}.parametrizations.weight.original1"
        if self._has_pt_key(orig0) and self._has_pt_key(orig1):
            return hashlib.sha256(f"wn2:{self._fp_pt(orig0)}:{self._fp_pt(orig1)}".encode()).hexdigest()
        wg = f"{prefix}.weight_g"
        wv = f"{prefix}.weight_v"
        if self._has_pt_key(wg) and self._has_pt_key(wv):
            return hashlib.sha256(f"wn:{self._fp_pt(wg)}:{self._fp_pt(wv)}".encode()).hexdigest()
        return self._fp_pt(f"{prefix}.weight")

    def _read_tensor(self, name: str) -> torch.Tensor | None:
        if name.startswith(_HIFT_UP_PREFIX):
            rate, prefix = name.removeprefix(_HIFT_UP_PREFIX).split("|")
            return self._fold_upsample(self._resolve_wn(prefix), int(rate))
        if name.startswith(_HIFT_WN_PREFIX):
            # craft.cosyvoice3.hift_wn.<prefix>|weight
            prefix, field = name[len(_HIFT_WN_PREFIX) :].split("|")
            if field != "weight":
                raise KeyError(f"Unsupported HiFT WN field {field!r}")
            w = self._resolve_wn(prefix)
            out_c, in_c, k = w.shape
            return w.reshape(out_c, in_c, 1, k).contiguous()

        if name.startswith(_HIFT_SNAKE_PREFIX):
            # craft.cosyvoice3.hift_snake.<prefix>|<alpha_scale|beta_safe>
            prefix, field = name[len(_HIFT_SNAKE_PREFIX) :].split("|")
            alpha = self._read_pt(f"{prefix}.alpha").detach().float().reshape(1, -1, 1)
            if field == "alpha_scale":
                return alpha.contiguous()
            if field == "beta_safe":
                denom = alpha + 1e-9
                min_abs = 1.0 / 65504.0
                clamped = torch.where(denom < 0, -min_abs, min_abs)
                return torch.where(denom.abs() < min_abs, clamped, denom).contiguous()
            raise KeyError(f"Unknown HiFT Snake field {field!r}")

        return self._read_pt(name).contiguous()

    def source_fingerprint(self, name: str) -> str:
        if name.startswith(_HIFT_UP_PREFIX):
            rate, prefix = name.removeprefix(_HIFT_UP_PREFIX).split("|")
            return hashlib.sha256(f"hift_up_v2:{rate}:{self._fp_wn(prefix)}".encode()).hexdigest()
        if name.startswith(_HIFT_WN_PREFIX):
            prefix, _ = name[len(_HIFT_WN_PREFIX) :].split("|")
            return self._fp_wn(prefix)
        if name.startswith(_HIFT_SNAKE_PREFIX):
            prefix, field = name[len(_HIFT_SNAKE_PREFIX) :].split("|")
            return hashlib.sha256(f"snake:{field}:{self._fp_pt(prefix + '.alpha')}".encode()).hexdigest()
        return self._fp_pt(name)


__all__ = [
    "CosyVoice3FlowWeightResolver",
    "CosyVoice3HiFTWeightResolver",
    "CosyVoice3LanguageWeightResolver",
]
