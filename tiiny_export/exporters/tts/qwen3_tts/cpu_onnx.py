"""CPU ONNX export wrappers and helpers for Qwen3-TTS Base variants."""

from __future__ import annotations

import json
from pathlib import Path

import onnx
import onnxsim
import torch
from torch.export import Dim

from .native.models.modeling_qwen3_tts import (
    Qwen3TTSForConditionalGeneration,
    dynamic_range_compression_torch,
    librosa_mel_fn,
)
from .native.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2_simple import Qwen3TTSTokenizerV2Model


def _validate_ptq(model_dir: str | Path) -> Path:
    root = Path(model_dir).expanduser().resolve()
    manifest_path = root / "tiiny_chimera_ptq.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1 or manifest.get("model_family") != "qwen3_tts":
            raise ValueError("unsupported Qwen3-TTS PTQ bundle")
    return root


def _load_export_module(model_class, model_dir: str | Path, **kwargs):
    return model_class.from_pretrained(_validate_ptq(model_dir), **kwargs).eval()


class Qwen3TTSSpeakerEmbeddingCPUEncoder(Qwen3TTSForConditionalGeneration):
    @torch.no_grad()
    def preprocess(self) -> None:
        mel = librosa_mel_fn(sr=24000, n_fft=1024, n_mels=128, fmin=0, fmax=12000)
        self.mel_basis = torch.from_numpy(mel).float()

    @torch.no_grad()
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        n_fft, hop_size, win_size = 1024, 256, 1024
        hann_window = torch.hann_window(win_size)
        padding = (n_fft - hop_size) // 2
        y = torch.nn.functional.pad(input.unsqueeze(0).unsqueeze(1), (padding, padding), mode="reflect").squeeze(1)
        spec = torch.stft(
            y,
            n_fft,
            hop_length=hop_size,
            win_length=win_size,
            window=hann_window,
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=False,
        )
        spec = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
        mel_spec = dynamic_range_compression_torch(torch.matmul(self.mel_basis.to(spec.dtype), spec))
        return self.speaker_encoder(mel_spec.transpose(1, 2))[0]


class Qwen3TTSTokenizerV2CPUEncoderHead(Qwen3TTSTokenizerV2Model):
    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        embeddings = self.encoder.encoder(input_values, padding_cache=None)
        return embeddings.transpose(1, 2)


class Qwen3TTSTokenizerV2CPUEncoder(Qwen3TTSTokenizerV2Model):
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        embeddings = self.encoder.downsample(embeddings.transpose(1, 2))
        codes = self.encoder.quantizer.encode(
            embeddings, min(self.encoder_valid_num_quantizers, self.encoder.config.num_quantizers)
        )
        return codes[: self.encoder_valid_num_quantizers, :].permute(1, 2, 0)


def _simplify_and_verify_onnx(onnx_file: Path) -> str:
    onnx_model = onnx.load(str(onnx_file))
    model_opt, check_ok = onnxsim.simplify(onnx_model)
    if check_ok:
        onnx_model = model_opt
        onnx.save(onnx_model, str(onnx_file))
    onnx.checker.check_model(onnx_model)
    return str(onnx_file)


def export_speaker_embedding_cpu(
    *,
    model_dir: str,
    model_name: str,
    output_dir: str,
    input_sequence_length: int = 32000,
) -> str:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model = _load_export_module(
        Qwen3TTSSpeakerEmbeddingCPUEncoder,
        model_dir,
        dtype=torch.float32,
        device_map="cpu",
    )
    model.preprocess()
    input_features = torch.randn(input_sequence_length, dtype=torch.float32)
    onnx_file = output_path / f"{model_name}_speaker_embedding.onnx"
    torch.onnx.export(
        model,
        input_features,
        onnx_file,
        input_names=["input_signal"],
        output_names=["speaker_embedding"],
        dynamic_axes={"input_signal": {0: "audio_length"}},
        export_params=True,
        do_constant_folding=True,
        opset_version=20,
        verbose=False,
    )
    return _simplify_and_verify_onnx(onnx_file)


def export_tokenizer_encoder_cpu(*, model_dir: str, model_name: str, output_dir: str) -> str:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model = _load_export_module(
        Qwen3TTSTokenizerV2CPUEncoder,
        model_dir,
        dtype=torch.float16,
        device_map="cpu",
    )
    with torch.no_grad():
        code_length = 61440 // model.config.encode_downsample_rate
        input_features = torch.randn(1, code_length, model.encoder.config.hidden_size, dtype=torch.float16)
        onnx_file = output_path / f"{model_name}_tokenizer_encoder.onnx"
        torch.onnx.export(
            model,
            input_features,
            onnx_file,
            input_names=["embeddings"],
            output_names=["audio_codes"],
            dynamic_axes={
                "embeddings": {1: "embedding_length"},
                "audio_codes": {2: "code_length"},
            },
            export_params=True,
            do_constant_folding=True,
            opset_version=21,
            verbose=False,
            dynamo=True,
        )
    return _simplify_and_verify_onnx(onnx_file)


def export_tokenizer_encoder_head_cpu(*, model_dir: str, model_name: str, output_dir: str) -> str:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model = _load_export_module(
        Qwen3TTSTokenizerV2CPUEncoderHead,
        model_dir,
        dtype=torch.float16,
        device_map="cpu",
    )
    with torch.no_grad():
        input_features = torch.randn(1, 1, 61440, dtype=torch.float16)
        onnx_file = output_path / f"{model_name}_tokenizer_encoder_head.onnx"
        torch.onnx.export(
            model,
            (input_features,),
            onnx_file,
            input_names=["input_values"],
            output_names=["embeddings"],
            dynamic_shapes={"input_values": {2: Dim("audio_length", min=4096)}},
            export_params=True,
            do_constant_folding=True,
            opset_version=21,
            verbose=False,
            dynamo=True,
        )
    return _simplify_and_verify_onnx(onnx_file)
