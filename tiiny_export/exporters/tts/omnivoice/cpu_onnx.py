"""Export the OmniVoice HiggsAudioV2Tokenizer reference audio encoder to CPU ONNX."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .specs import DEFAULT_MODEL_DIR


REFERENCE_ENCODER_ONNX_FILENAME = "audio_tokenizer_encoder.onnx"


def _load_codec(model_dir: str):
    from transformers import HiggsAudioV2TokenizerModel

    return HiggsAudioV2TokenizerModel.from_pretrained(
        str(Path(model_dir) / "audio_tokenizer"), dtype=torch.float32, local_files_only=True
    ).eval()


class OmniVoiceReferenceAudioEncoder(nn.Module):
    """Wrap HiggsAudioV2Tokenizer encoding for variable-length 24 kHz + 16 kHz inputs."""

    def __init__(self, codec: nn.Module) -> None:
        super().__init__()
        self.codec = codec
        self.bandwidth = codec.config.target_bandwidths[-1]
        self.semantic_downsample_factor = int(getattr(codec.config, "semantic_downsample_factor", 1))

    def forward(self, audio_24k: torch.Tensor, audio_16k: torch.Tensor) -> torch.Tensor:
        semantic_input = F.pad(audio_16k, (160, 160))
        hidden_states = self.codec.semantic_model(semantic_input, output_hidden_states=True).hidden_states
        semantic_features = torch.stack(list(hidden_states), dim=1).mean(dim=1)
        if self.semantic_downsample_factor > 1:
            semantic_features = semantic_features[:, :: self.semantic_downsample_factor, :]
        e_semantic = self.codec.encoder_semantic(semantic_features.transpose(1, 2))
        e_acoustic = self.codec.acoustic_encoder(audio_24k)
        embeddings = torch.cat([e_acoustic, e_semantic], dim=1)
        embeddings = self.codec.fc(embeddings.transpose(1, 2)).transpose(1, 2)
        audio_codes = self.codec.quantizer.encode(embeddings, self.bandwidth)
        return audio_codes.transpose(0, 1)


def export_reference_audio_encoder(*, model_dir: str = DEFAULT_MODEL_DIR, output_dir: str, **_kwargs) -> str:
    torch.set_num_threads(4)
    codec = _load_codec(model_dir)
    if hasattr(codec, "semantic_model"):
        if hasattr(codec.semantic_model, "set_attn_implementation"):
            codec.semantic_model.set_attn_implementation("eager")
        elif hasattr(codec.semantic_model, "config"):
            codec.semantic_model.config._attn_implementation = "eager"

    hop = int(codec.config.hop_length)
    sample_rate = int(codec.config.sample_rate)
    semantic_sample_rate = int(codec.config.semantic_sample_rate)
    frames = 25
    samples_24k = frames * hop
    samples_16k = frames * (hop * semantic_sample_rate // sample_rate)

    path = Path(output_dir).resolve() / REFERENCE_ENCODER_ONNX_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = OmniVoiceReferenceAudioEncoder(codec).eval()
    audio_24k = torch.randn(1, 1, samples_24k, dtype=torch.float32)
    audio_16k = torch.randn(1, samples_16k, dtype=torch.float32)

    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (audio_24k, audio_16k),
            str(path),
            input_names=["audio_24k", "audio_16k"],
            output_names=["audio_codes"],
            dynamic_axes={
                "audio_24k": {2: "num_samples_24k"},
                "audio_16k": {1: "num_samples_16k"},
                "audio_codes": {2: "num_frames"},
            },
            opset_version=17,
            dynamo=False,
        )
    return str(path)
