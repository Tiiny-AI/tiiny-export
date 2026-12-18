"""Runtime inputs and manifest-resolved graph paths for Transcribe packages."""

import os

from .metadata import network_states, read_metadata
from .specs import GRAPH_COMPONENTS, MODEL_TYPE, component_lengths
from .timestamp_config import read_timestamp_config


def build_config(*, model_name, model_dir, cfg, output_dir, artifact_registry):
    lengths = cfg.input_sequence_lengths
    if 2 not in lengths or 1 in lengths or len(lengths) != 2 or max(lengths) < 64 or max(lengths) % 64:
        raise ValueError("The MTP package requires one aligned prefill bucket and merged verify bucket 2")
    metadata, graphs = read_metadata(model_dir), {}
    for kind in GRAPH_COMPONENTS:
        buckets = {}
        for length in component_lengths(cfg, kind):
            path = artifact_registry.get_hmm(kind, length)
            if not path:
                raise RuntimeError(f"Missing required HMM artifact: {kind}[{length}]")
            buckets[str(length)] = os.path.relpath(path, output_dir) if os.path.isabs(path) else path
        graphs[kind] = buckets
    head_path = artifact_registry.get_onnx("diar_head", "dynamic")
    if not head_path:
        raise RuntimeError("Missing required CPU ONNX artifact: diar_head[dynamic]")
    # The pipeline copies CPU ONNX files to the package root; never publish a work-dir path.
    head_name = os.path.basename(head_path)
    if not os.path.isfile(os.path.join(output_dir, head_name)):
        raise FileNotFoundError(f"Missing packaged CPU ONNX artifact: {head_name}")
    graphs["diar_head"] = {"dynamic": head_name}
    states = {name: dict(shape=state["shape"]) for name, state in network_states(metadata).items()}
    timestamp = read_timestamp_config(model_dir)
    runtime_metadata = {
        key: metadata[key] for key in ("pattern", "hidden_size", "vocab_size", "audio_token_id", "eos_token_ids")
    }
    runtime_metadata["speaker_activity_threshold"] = metadata["audio"]["speaker_activity_threshold"]
    runtime_metadata["speaker_cache"] = {
        key: value
        for key, value in metadata["speaker_cache"].items()
        if key
        in (
            "use_learnable_sil_emb",
            "spkcache_sil_frames_per_spk",
            "pred_score_threshold",
            "min_pos_scores_rate",
            "scores_boost_latest",
            "strong_boost_rate",
            "weak_boost_rate",
            "max_index",
        )
    }
    config = dict(
        model_type=MODEL_TYPE,
        abi_version=9,
        graphs=graphs,
        tokenizer_dir=model_name,
        embedding_path="token_embedding.safetensors",
        audio_runtime_path="audio_runtime.safetensors",
        metadata=runtime_metadata,
        context_length=cfg.context_length,
        max_audio_seconds=cfg.max_audio_seconds,
        states=states,
        streaming=dict(
            chunk_frames=500,
            left_context_frames=50,
            right_context_frames=50,
            fifo_frames=40,
            speaker_cache_frames=188,
            update_period_frames=300,
            asr_length=cfg.streaming_asr_length,
            fusion_length=cfg.streaming_fusion_length,
            max_audio_seconds=3600,
        ),
        timestamp_head=dict(
            input_hidden_size=timestamp["hidden_size"],
            upsampling_factor=timestamp["upsampling_factor"],
            vocab_size=timestamp["vocab_size"],
            output_vocab_size=timestamp["padded_vocab_size"],
            blank_token_id=timestamp["blank_token_id"],
            tokenizer_dir="alignment_tokenizer",
            alignment_config_path="timestamp_config.json",
            frame_seconds=0.08 / timestamp["upsampling_factor"],
        ),
    )
    weight_manifests = artifact_registry.get_weight_manifests(GRAPH_COMPONENTS)
    if weight_manifests:
        config["weight_manifests"] = weight_manifests
    return config
