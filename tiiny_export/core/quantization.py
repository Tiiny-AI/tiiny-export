"""Lightweight CLI quantization policy shared by model export backends."""

from __future__ import annotations

import argparse
from typing import Any


_SUPPORTED_BITS = (4, 8)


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
            raise ValueError(f"quant group {name!r} bits must be 4 or 8, got {bits!r}")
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
            raise ValueError(f"quant group {name!r} bits must be 4 or 8, got {bits!r}")
        return int(bits)

    if "ffn" in groups and "mlp" in groups:
        raise ValueError("use either the 'ffn' or 'mlp' quant group, not both")
    attention = group_bits("attention")
    if moe:
        return {"base": base, "attention": attention, "moe": group_bits("moe")}
    ffn = group_bits("ffn" if "ffn" in groups else "mlp")
    return {"base": base, "attention": attention, "ffn": ffn}
