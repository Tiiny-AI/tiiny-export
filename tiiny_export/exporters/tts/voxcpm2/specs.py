"""Model-family configuration and constants for VoxCPM2."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VoxCPM2Config:
    """Model-family configuration for VoxCPM2."""

    model_dir: str
    context_length: int
    input_sequence_lengths: tuple[int, ...]
    lm_names: tuple[str, ...]
    llm_layers: dict[str, int]
    embeddings: dict[str, str]
    audio_vae_latent_chunk_size: int
    audio_vae_encoder_patch_chunk_size: int
    feat_encoder_layers: int
    feat_encoder_sequence_lengths: tuple[int, ...]
    dit_layers: int
    audio_vae_encoder_layers: int
    audio_vae_decoder_layers: int


MODELS: dict[str, VoxCPM2Config] = {
    "voxcpm2": VoxCPM2Config(
        model_dir="openbmb/VoxCPM2",
        context_length=8192,
        input_sequence_lengths=(256, 1),
        lm_names=("base_lm", "residual_lm"),
        llm_layers={"base_lm": 28, "residual_lm": 8},
        embeddings={
            "base_lm_token_embedding.safetensors": "base_lm_token_embedding.safetensors",
        },
        audio_vae_latent_chunk_size=32,
        audio_vae_encoder_patch_chunk_size=16,
        feat_encoder_layers=12,
        feat_encoder_sequence_lengths=(1, 16, 64),
        dit_layers=12,
        audio_vae_encoder_layers=4,
        audio_vae_decoder_layers=6,
    ),
}

# Ten Euler steps skip the first zero update; each remaining call batches both CFG branches.
FUSED_DIT_CALLS = 9
FSQ_READOUT_FILE = "fsq_readout.safetensors"
