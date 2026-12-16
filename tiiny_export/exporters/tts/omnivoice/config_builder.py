import json
from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry

from .specs import CODEC_DECODER, MODEL_BUCKETS, MODEL_TYPE, RUNTIME_FILES


def _package_path(path: str, target: Path) -> str:
    artifact = Path(path)
    artifact = artifact if artifact.is_absolute() else target / artifact
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    return str(artifact.resolve().relative_to(target))


def build_config(registry: ArtifactRegistry, output_dir: str) -> dict:
    target = Path(output_dir).resolve()
    models = {}
    for component, buckets in MODEL_BUCKETS.items():
        models[component] = {}
        for size in buckets:
            path = registry.get_hmm(component, size)
            if not path:
                raise RuntimeError(f"Missing HMM artifact: {component}[{size}]")
            models[component][str(size)] = _package_path(path, target)
    for name in (
        *RUNTIME_FILES,
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
        "audio_tokenizer/config.json",
        "audio_tokenizer/model.safetensors",
        "audio_tokenizer/preprocessor_config.json",
    ):
        if not (target / name).is_file():
            raise FileNotFoundError(target / name)
    encoder_onnx = registry.get_onnx("reference_audio_encoder", "__default__")
    if not encoder_onnx:
        raise RuntimeError("Missing CPU ONNX artifact: reference_audio_encoder")
    encoder_onnx_rel = _package_path(Path(encoder_onnx).name, target)
    config = json.loads((target / "model_config.json").read_text())
    codec = json.loads((target / "codec_config.json").read_text())
    hop = 1
    for ratio in codec["acoustic_model_config"]["upsampling_ratios"]:
        hop *= ratio
    result = {
        "model_type": MODEL_TYPE,
        "models": models,
        "sample_rate": codec["sample_rate"],
        "hop_length": hop,
        "num_audio_codebook": config["num_audio_codebook"],
        "audio_vocab_size": config["audio_vocab_size"],
        "audio_mask_id": config["audio_mask_id"],
        "denoiser": {
            "batch_size": 2,
            "logit_vocab_size": (config["audio_vocab_size"] + 63) // 64 * 64,
            "sampling": "cpu",
        },
        "codec_decoder": dict(CODEC_DECODER),
        "assets": {
            "embeddings": "embeddings.safetensors",
            "codebooks": "codebooks.safetensors",
            "tokenizer": "tokenizer",
            "reference_audio_encoder": "audio_tokenizer",
            "reference_audio_encoder_onnx": encoder_onnx_rel,
        },
    }
    weight_manifests = registry.get_weight_manifests(tuple(MODEL_BUCKETS))
    if weight_manifests:
        for path in {path for package in registry.get_weight_packages().values() for path in package.values()}:
            _package_path(path, target)
        result["weight_manifests"] = {
            component: _package_path(path, target) for component, path in weight_manifests.items()
        }
    return result
