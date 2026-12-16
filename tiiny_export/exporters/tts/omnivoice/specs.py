from pathlib import Path

from tiiny_export.exporters.common.component_spec import AssetSpec, ComponentSpec


MODEL_TYPE = "omnivoice"
DEFAULT_MODEL_DIR = "k2-fsa/OmniVoice"
PACKAGE_NAME = "OmniVoice"
DENOISER_LENGTHS = (64, 128, 256, 512, 768, 1024)
CODEC_HEAD_FRAMES = (32, 64, 128)
CODEC_TAIL_LENGTHS = (1280,)
MODEL_BUCKETS = {
    "denoiser": DENOISER_LENGTHS,
    "codec_head": CODEC_HEAD_FRAMES,
    "codec_tail": CODEC_TAIL_LENGTHS,
}
CODEC_DECODER = {"head_halo": 10, "head_scale": 40, "tail_halo": 32, "tail_scale": 24, "minimum_frames": 32}
RUNTIME_FILES = ("embeddings.safetensors", "codebooks.safetensors", "model_config.json", "codec_config.json")


def _export_reference_audio_encoder(**kwargs) -> str:
    from .cpu_onnx import export_reference_audio_encoder

    return export_reference_audio_encoder(**kwargs)


def build_reference_audio_encoder_spec(model_dir: str) -> ComponentSpec:
    source = Path(model_dir).resolve()
    return ComponentSpec(
        name="reference_audio_encoder",
        kind="cpu_onnx",
        export_fn=_export_reference_audio_encoder,
        assets=tuple(
            AssetSpec(str(source / "audio_tokenizer" / name), f"audio_tokenizer/{name}", required=True)
            for name in ("config.json", "model.safetensors", "preprocessor_config.json")
        ),
    )
