"""Concise runtime contract resolved from the component artifact registry."""

from pathlib import Path

from .specs import (
    CONTEXT_LENGTH,
    FLOW_CACHE_LENGTH,
    FLOW_CHUNK_FRAMES,
    HIFT_CHUNK,
    HIFT_LEFT_CONTEXT,
    HIFT_RIGHT_CONTEXT,
    HIFT_WINDOW,
    MEL_BUCKETS,
    MODEL_TYPE,
    PREFILL_LENGTH,
)


def build_config(registry, output_dir):
    def hmm(component, key):
        value = registry.get_hmm(component, key)
        if not value:
            raise ValueError(f"Missing {component}[{key}]")
        path = Path(value)
        return str(path.resolve().relative_to(Path(output_dir).resolve())) if path.is_absolute() else str(path)

    def cpu(component):
        value = registry.get_onnx(component, "__default__")
        if not value:
            raise ValueError(f"Missing {component}")
        return Path(value).name

    config = {
        "model_type": MODEL_TYPE,
        "sample_rate": 24000,
        "tokenizer_dir": "tokenizer",
        "embeddings_path": "embeddings.safetensors",
        "language": {
            "context_length": CONTEXT_LENGTH,
            "prefill_length": PREFILL_LENGTH,
            "prefill_path": hmm("language", PREFILL_LENGTH),
            "decode_path": hmm("language", 1),
            "speech_vocab_size": 6561,
            "control_tokens": 200,
            "sos_token_id": 6561,
            "eos_token_id": 6562,
            "task_token_id": 6563,
            "fill_token_id": 6564,
            "end_of_prompt_id": 151646,
            "sampling": {"top_p": 0.8, "top_k": 25, "window": 10, "repetition_threshold": 0.1},
        },
        "reference": {
            "speaker_path": cpu("speaker_encoder"),
            "tokenizer_path": cpu("speech_tokenizer"),
            "input_sample_rate": 16000,
            "max_seconds": 30,
        },
        "flow": {
            "conditioning_path": cpu("conditioning"),
            "bucket_paths": {str(n): hmm("flow", n) for n in MEL_BUCKETS},
            "token_rate": 25,
            "token_mel_ratio": 2,
            "attention_mask": "additive_chunk_causal",
            "cache_length": FLOW_CACHE_LENGTH,
            "chunk_frames": FLOW_CHUNK_FRAMES,
        },
        "hift": {
            "path": hmm("hift", HIFT_WINDOW),
            "window_frames": HIFT_WINDOW,
            "chunk_frames": HIFT_CHUNK,
            "left_context_frames": HIFT_LEFT_CONTEXT,
            "right_context_frames": HIFT_RIGHT_CONTEXT,
            "f0_path": cpu("f0_predictor"),
            "nsf_path": "nsf.safetensors",
            "harmonics": 8,
            "sine_amplitude": 0.1,
            "noise_std": 0.003,
            "voiced_threshold": 10,
            "mel_hop": 480,
            "stft_size": 16,
            "stft_hop": 4,
            "audio_limit": 0.99,
        },
    }
    weights = registry.get_weight_manifests(("language", "flow", "hift"))
    if weights:
        config["weight_manifests"] = {
            name: (
                str(Path(path).resolve().relative_to(Path(output_dir).resolve())) if Path(path).is_absolute() else path
            )
            for name, path in weights.items()
        }
    return config
