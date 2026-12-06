"""Numerical diagnostics for floating reference execution."""

from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class TensorMetrics:
    finite: bool
    cosine: float | None
    relative_l2: float | None
    max_absolute_error: float | None

    def passes(self, *, min_cosine: float = 0.99, max_relative_l2: float = 0.2) -> bool:
        return (
            self.finite
            and self.cosine is not None
            and self.relative_l2 is not None
            and self.cosine >= min_cosine
            and self.relative_l2 <= max_relative_l2
        )

    def to_manifest(self) -> dict:
        return asdict(self)


def compare_tensors(actual: torch.Tensor, expected: torch.Tensor) -> TensorMetrics:
    """Require matching shapes; evaluate numerical tolerance separately from dtype."""
    if actual.shape != expected.shape:
        raise ValueError(f"reference shape mismatch: {tuple(actual.shape)} vs {tuple(expected.shape)}")
    if not actual.numel():
        raise ValueError("reference comparison requires nonempty tensors")
    left, right = actual.detach().double().flatten(), expected.detach().to(actual.device).double().flatten()
    if not bool(torch.isfinite(left).all() & torch.isfinite(right).all()):
        return TensorMetrics(False, None, None, None)
    delta = left - right
    a, b = left.norm(), right.norm()
    denominator = (a * b).item()
    cosine = left.dot(right).item() / denominator if denominator else float(a.item() == b.item() == 0)
    return TensorMetrics(
        True, max(-1.0, min(1.0, cosine)), delta.norm().item() / max(b.item(), 1e-30), delta.abs().max().item()
    )


def compare_routes(actual: torch.Tensor, expected: torch.Tensor, *, k: int) -> dict:
    """Report expert-set divergence and selection margins without making routing a pass gate."""
    if actual.shape != expected.shape or not 1 <= k < actual.shape[-1]:
        raise ValueError("routing scores must have matching shapes and 1 <= k < num_experts")
    a_values, a_indices = actual.float().topk(k + 1, dim=-1)
    b_values, b_indices = expected.to(actual.device).float().topk(k + 1, dim=-1)
    overlap = (a_indices[..., :k, None] == b_indices[..., None, :k]).any(-1).float().mean(-1)
    return {
        "expert_overlap": overlap.mean().item(),
        "different_expert_sets": (overlap < 1).float().mean().item(),
        "actual_min_margin": (a_values[..., k - 1] - a_values[..., k]).min().item(),
        "reference_min_margin": (b_values[..., k - 1] - b_values[..., k]).min().item(),
        "scores": compare_tensors(actual, expected).to_manifest(),
    }
