"""Drama 3 temporal Codebook-MTP layers, sharing the backbone's gated GQA and RMSNorm."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tiiny_craft import CheckpointBinding, Tensor, TensorTransform, add, concat, mul, nn, silu

from .model import CachePorts, Drama3Attention, Drama3RMSNorm
from .specs import CodebookMTPConfig
from .weights import mtp_attention_bindings


if TYPE_CHECKING:
    from .graph import Drama3Precision


# Fish uses FP32 for the down-projection sum. As in Qwen3-TTS, rescale the residual
# before the final RMSNorm, folding the same factor into w2 before quantization.
_RESIDUAL_SCALE = 1.0 / 16.0


class MTPFeedForward(nn.Module):
    def __init__(self, config: CodebookMTPConfig, bits: int) -> None:
        dim, width = config.hidden_size, config.intermediate_size
        self.w1 = nn.Linear(dim, width, bits=bits, bias=False)
        self.w3 = nn.Linear(dim, width, bits=bits, bias=False)
        self.w2 = nn.Linear(width, dim, bits=bits, bias=False)
        self.set_checkpoint_bindings(
            {"w2.weight": CheckpointBinding("w2.weight", transforms=(TensorTransform.scale(_RESIDUAL_SCALE),))}
        )

    def forward(self, hidden: Tensor) -> Tensor:
        return self.w2(mul(silu(self.w1(hidden)), self.w3(hidden)))


class MTPTransformerLayer(nn.Module):
    def __init__(
        self, config: CodebookMTPConfig, sequence_length: int, context_length: int, precision: Drama3Precision
    ) -> None:
        self.attention_norm = Drama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention = Drama3Attention(
            config,
            sequence_length=sequence_length,
            context_length=context_length,
            bits=precision.attention_weights,
            qkvp_bits=precision.attention_qkvp,
        )
        self.attention.set_checkpoint_bindings(mtp_attention_bindings(config))
        self.ffn_norm = Drama3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward = MTPFeedForward(config, precision.ffn_weights)

    def forward(
        self, hidden: Tensor, valid: Tensor, current: Tensor, cos: Tensor, sin: Tensor, ports: CachePorts[Tensor]
    ) -> Tensor:
        attended = self.attention(self.attention_norm(hidden), ports, valid, current, cos, sin)
        hidden = add(hidden, attended)
        return add(mul(hidden, _RESIDUAL_SCALE), self.feed_forward(self.ffn_norm(hidden)))


class MTPLayer(nn.Model):
    """Shared layers take the next c0. Residual layer j takes the next c[j-1] to predict c[j]."""

    def __init__(
        self,
        config: CodebookMTPConfig,
        sequence_length: int,
        context_length: int,
        precision: Drama3Precision,
        *,
        shared: bool,
    ) -> None:
        dim, eps = config.hidden_size, config.rms_norm_eps
        self.embedding = nn.Embedding(config.vocab_size, dim)
        self.enorm = Drama3RMSNorm(dim, eps=eps)
        self.hnorm = Drama3RMSNorm(dim, eps=eps)
        self.eh_proj = nn.Linear(2 * dim, dim, bits=precision.attention_weights, bias=False)
        self.transformer_layer = MTPTransformerLayer(config, sequence_length, context_length, precision)
        self.final_layernorm = Drama3RMSNorm(dim, eps=eps * _RESIDUAL_SCALE**2)
        name = "semantic_embedding" if shared else "codebook_embedding"
        self.set_checkpoint_bindings({"embedding.weight": CheckpointBinding(f"{name}.weight")})

    def _mix(
        self,
        hidden: Tensor,
        embedding: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        mixed = self.eh_proj(concat((self.enorm(embedding), self.hnorm(hidden)), 2))
        return self.final_layernorm(self.transformer_layer(mixed, valid, current, cos, sin, ports))

    def forward(
        self,
        hidden: Tensor,
        code_ids: Tensor,
        semantic: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        embedding = mul(self.embedding(code_ids), semantic)
        return self._mix(hidden, embedding, valid, current, cos, sin, ports)


class MTPFirstSharedLayer(MTPLayer):
    def forward(
        self,
        hidden: Tensor,
        code_ids: Tensor,
        semantic: Tensor,
        valid: Tensor,
        current: Tensor,
        cos: Tensor,
        sin: Tensor,
        unseen: Tensor,
        ports: CachePorts[Tensor],
    ) -> Tensor:
        # The next-row mask gates c0 only. The current row's c2..c9 sum has its own mask upstream.
        embedding = add(mul(self.embedding(code_ids), semantic), unseen)
        return self._mix(hidden, embedding, valid, current, cos, sin, ports)


class MTPHead(nn.Model):
    def __init__(self, config: CodebookMTPConfig, bits: int) -> None:
        self.proj = nn.Linear(config.hidden_size, config.vocab_size, bits=bits, bias=False)
        self.set_checkpoint_bindings({"proj.weight": CheckpointBinding("weight")})

    def forward(self, hidden: Tensor) -> Tensor:
        return self.proj(hidden)
