"""Structured results for optional executable smoke tools, not production model metadata."""

from dataclasses import asdict, dataclass


@dataclass
class SmokeReport:
    operator: str
    compiled: bool = False
    packaged: bool = False
    numerical_validation: bool = False
    kernel: str | None = None
    hmm: str | None = None
    max_abs_error: float | None = None
    error: str | None = None

    def to_json(self) -> str:
        import json

        return json.dumps(asdict(self), indent=2)
