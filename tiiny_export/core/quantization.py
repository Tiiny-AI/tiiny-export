"""Lightweight CLI quantization policy shared by model export backends."""

from __future__ import annotations

import argparse
from typing import Any


_SUPPORTED_BITS = (4, 5, 6, 7, 8)
SUPPORTED_WEIGHT_BITS = _SUPPORTED_BITS
SUPPORTED_ACT_BITS = (8, 16)


def resolve_component_quantization(
    *,
    components: tuple[str, ...],
    attention_components: tuple[str, ...] = (),
    default_weight_bits: int | dict[str, int] = 8,
    default_act_bits: int | dict[str, int] = 16,
    weight_bits: int | None = None,
    act_bits: int | None = None,
    quant_groups: dict[str, Any] | None = None,
) -> dict[str, dict[str, int]]:
    """Resolve per-component SSFP weight and activation bit widths.

    Each model provides its verified default weight/activation bits per component.
    Explicit ``weight_bits``, ``act_bits``, and ``quant_groups`` override those
    defaults without altering unspecified components.
    """
    if weight_bits is not None and (type(weight_bits) is not int or weight_bits not in SUPPORTED_WEIGHT_BITS):
        raise ValueError(f"weight_bits must be one of {SUPPORTED_WEIGHT_BITS}, got {weight_bits!r}")
    if act_bits is not None and (type(act_bits) is not int or act_bits not in SUPPORTED_ACT_BITS):
        raise ValueError(f"act_bits must be one of {SUPPORTED_ACT_BITS}, got {act_bits!r}")

    allowed = (*components, "attention", "ffn", "mlp") if attention_components else components
    overrides = resolve_weight_groups(quant_groups, allowed=allowed)
    if "ffn" in overrides and "mlp" in overrides:
        raise ValueError("use either the 'ffn' or 'mlp' quant group, not both")

    attn_set = set(attention_components)
    result: dict[str, dict[str, int]] = {}
    for component in components:
        base_default = (
            default_weight_bits[component] if isinstance(default_weight_bits, dict) else int(default_weight_bits)
        )
        act_default = default_act_bits[component] if isinstance(default_act_bits, dict) else int(default_act_bits)
        bits = overrides.get(component, base_default if weight_bits is None else weight_bits)
        resolved_act = act_default if act_bits is None else act_bits
        entry: dict[str, int] = {"bits": bits, "act_bits": resolved_act}
        if component in attn_set:
            ffn_override = overrides.get("ffn", overrides.get("mlp"))
            entry["attention_bits"] = overrides.get("attention", bits)
            entry["ffn_bits"] = bits if ffn_override is None else ffn_override
            entry["head_bits"] = bits
        result[component] = entry
    return result


def resolve_weight_groups(quant_groups: dict[str, Any] | None, *, allowed: tuple[str, ...]) -> dict[str, int]:
    """Validate explicit SSFP weight overrides without assigning model-specific defaults."""
    groups = dict(quant_groups or {})
    if unknown := set(groups) - set(allowed):
        raise ValueError(f"unsupported quant group(s) {sorted(unknown)}; expected {', '.join(allowed)}")
    result = {}
    for name, spec in groups.items():
        if not isinstance(spec, dict) or set(spec) != {"w_schema"}:
            raise ValueError(f"quant group {name!r} supports only w_schema")
        schema = spec["w_schema"]
        if not isinstance(schema, dict) or set(schema) - {"bits", "fp_mode"} or schema.get("fp_mode", "ssfp") != "ssfp":
            raise ValueError(f"quant group {name!r} must use an SSFP weight schema with bits and optional fp_mode")
        bits = schema.get("bits")
        if type(bits) is not int or bits not in _SUPPORTED_BITS:
            raise ValueError(f"quant group {name!r} bits must be one of {_SUPPORTED_BITS}, got {bits!r}")
        result[name] = bits
    return result


def parse_quant_groups(value: str) -> dict[str, dict]:
    value = value.strip()
    if not value:
        raise argparse.ArgumentTypeError("--quant-groups cannot be empty")

    quant_groups: dict[str, dict] = {}
    for item in value.split(","):
        entry = item.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise argparse.ArgumentTypeError("Invalid --quant-groups entry. Expected format like attention=8,ffn=4")
        group_name, bits_text = entry.split("=", 1)
        group_name = group_name.strip()
        bits_text = bits_text.strip()
        if not group_name:
            raise argparse.ArgumentTypeError("Quant group name cannot be empty")
        try:
            bits = int(bits_text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid quant bit for group '{group_name}': {bits_text}") from exc
        quant_groups[group_name] = {
            "w_schema": {
                "bits": bits,
                "fp_mode": "ssfp",
            }
        }

    if not quant_groups:
        raise argparse.ArgumentTypeError("--quant-groups did not contain any valid group assignment")
    return quant_groups


def resolve_quant_bits(*, int8: bool, quant_groups: dict[str, Any] | None, moe: bool) -> dict[str, int]:
    """Resolve the fixed SSFP policy into per-group bit widths.

    Group names follow the LLM exporter: ``attention`` plus ``ffn``/``mlp`` for
    dense FFNs or ``moe`` for sparse expert FFNs. Only SSFP schemas are accepted
    so a craft export cannot silently describe a different weight policy.
    """
    base = 8 if int8 else 4
    allowed = {"attention", "moe"} if moe else {"attention", "ffn", "mlp"}
    groups = dict(quant_groups or {})
    unknown = set(groups) - allowed
    if unknown:
        expected = ", ".join(sorted(allowed))
        raise ValueError(f"unsupported quant group(s) {sorted(unknown)}; expected {expected}")

    def group_bits(name: str) -> int:
        spec = groups.get(name)
        if spec is None:
            return base
        schema = spec.get("w_schema") if isinstance(spec, dict) else None
        if not isinstance(schema, dict) or schema.get("fp_mode", "ssfp") != "ssfp":
            raise ValueError(f"quant group {name!r} must use fp_mode='ssfp'")
        bits = schema.get("bits")
        if bits not in _SUPPORTED_BITS:
            raise ValueError(f"quant group {name!r} bits must be one of {_SUPPORTED_BITS}, got {bits!r}")
        return int(bits)

    if "ffn" in groups and "mlp" in groups:
        raise ValueError("use either the 'ffn' or 'mlp' quant group, not both")
    attention = group_bits("attention")
    if moe:
        return {"base": base, "attention": attention, "moe": group_bits("moe")}
    ffn = group_bits("ffn" if "ffn" in groups else "mlp")
    return {"base": base, "attention": attention, "ffn": ffn}
