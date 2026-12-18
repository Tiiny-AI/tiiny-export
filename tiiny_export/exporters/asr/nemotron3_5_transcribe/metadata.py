"""Checkpoint metadata and graph-ABI derivation for Nemotron-3.5-Transcribe."""

import json
from pathlib import Path


def read_metadata(model_dir):
    root = json.loads((Path(model_dir) / "config.json").read_text())
    if root.get("model_type") != "nemo_speechlm":
        raise ValueError("Expected the NeMo SpeechLM safetensors checkpoint")
    pe = root.get("pe_encoder_config")
    if pe is not None:
        if (
            pe.get("speaker_feature_mode") != "thresholded"
            or pe.get("speaker_activity_threshold") != 0.5
            or pe.get("spk_kernel_scale", 1.0) != 1.0
            or pe.get("asr_normalize_type") != "per_feature"
            or pe.get("diar_normalize_type") not in ("NA", None)
        ):
            raise ValueError("Unsupported speaker fusion or audio normalization contract")
        if not pe["diarization_model_cfg"]["high_resolution"]:
            raise ValueError("Expected the high-resolution Sortformer speaker head")
        for name, audio in (("asr", pe["asr_encoder_cfg"]), ("diar", pe["diarization_model_cfg"]["encoder"])):
            if (
                audio.get("attn_mode", "full") != "full"
                or audio.get("self_attention_model") != "rope"
                or audio.get("xscaling", False)
                or not audio.get("pre_block_norm", True)
                or audio.get("qk_norm", False) != (name == "asr")
            ):
                raise ValueError(f"Unsupported {name} audio encoder configuration")
    c = root["llm_config"]
    kinds = {"mamba": "M", "attention": "*", "moe": "E"}
    pattern = "".join(kinds[k] for k in c["layers_block_type"])
    if c["n_group"] != 1 or c["topk_group"] != 1 or c.get("moe_latent_size") is not None:
        raise ValueError("Only ungrouped, non-latent MoE routing is supported")
    if c["mlp_hidden_act"] != "relu2" or not c["norm_topk_prob"] or c["n_shared_experts"] != 1:
        raise ValueError("Expected normalized top-k ReLU2 experts and one shared expert")
    if c["residual_in_fp32"] or c["sliding_window"] is not None or c["conv_kernel"] != 4:
        raise ValueError("Unsupported residual, attention window, or Mamba convolution configuration")
    h, d, g, n = (c[k] for k in ("mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size"))
    if h % g or d % 64 or n % 64 or c["num_attention_heads"] % c["num_key_value_heads"]:
        raise ValueError("Unsupported head grouping or unaligned Mamba dimensions")
    upper = c["time_step_limit"][1]
    if upper == {"__float__": "Infinity"} or upper == float("inf"):
        upper = None
    return dict(
        pattern=pattern,
        hidden_size=c["hidden_size"],
        vocab_size=c["vocab_size"],
        intermediate_size=c["intermediate_size"],
        epsilon=c["layer_norm_epsilon"],
        mamba_heads=h,
        mamba_groups=g,
        head_dim=d,
        padded_head_dim=d,
        state_dim=n,
        conv_kernel=4,
        conv_channels=h * d + 2 * g * n,
        dt_width=((h + 63) // 64) * 64,
        dt_min=c["time_step_limit"][0],
        dt_max=upper,
        attention_heads=c["num_attention_heads"],
        kv_heads=c["num_key_value_heads"],
        attention_head_dim=c["head_dim"],
        num_experts=c["n_routed_experts"],
        top_k=c["num_experts_per_tok"],
        routed_scale=c["routed_scaling_factor"],
        shared_intermediate_size=c["moe_shared_expert_intermediate_size"],
        audio=root["audio_config"],
        audio_token_id=root["audio_token_id"],
        eos_token_ids=root["eos_token_id"],
        mtp=root.get("mtp", {}),
        speaker_cache=root.get("pe_encoder_config", {}).get("diarization_model_cfg", {}).get("sortformer_modules", {}),
    )


def network_graph_names(metadata, length):
    inputs = ["inputs_embeds", "past_seq_length", "current_input_length"]
    if length >= 64:
        inputs.append("linear_mask")
    outputs = ["logits"]
    for i, kind in enumerate(metadata["pattern"]):
        if kind == "M":
            inputs += [f"conv_state_{i}", f"ssm_state_{i}"]
            outputs.append(f"conv_out_{i}")
            if length == 1:
                outputs.append(f"state_out_{i}")
        elif kind == "*":
            inputs += [f"past_key_cache_{i}", f"past_value_cache_{i}"]
    return inputs, outputs


def network_states(metadata):
    states = {}
    for i, kind in enumerate(metadata["pattern"]):
        if kind == "M":
            states[f"conv_state_{i}"] = {
                "shape": [1, 3, metadata["conv_channels"]],
                "prefill_output": f"conv_out_{i}",
                "decode_output": f"conv_out_{i}",
            }
            states[f"ssm_state_{i}"] = {
                "shape": [1, metadata["mamba_heads"], metadata["state_dim"], metadata["padded_head_dim"]],
                "prefill_output": None,
                "decode_output": f"state_out_{i}",
            }
    return states


def mtp_graph_names(metadata, length):
    if length != 2 and (length < 64 or length % 64):
        raise ValueError("Expected a 64-aligned prefill bucket or merged verify bucket 2")
    inputs, _ = network_graph_names(metadata, length)
    index = len(metadata["pattern"])
    if length == 2:
        inputs += ["mtp_inputs_embeds", "previous_hidden", "mtp_past_length", "mtp_current_input_length"]
        outputs = ["logits", "draft_id", "hidden_1", "hidden_2"]
    else:
        inputs += ["teacher_embeddings", "mtp_current_input_length"]
        outputs = ["logits", "hidden_out", "mtp_hidden_out"]
    inputs += [f"past_key_cache_{index}", f"past_value_cache_{index}"]
    for i, kind in enumerate(metadata["pattern"]):
        if kind == "M":
            outputs += [f"conv_1_{i}", f"ssm_1_{i}", f"conv_2_{i}", f"ssm_2_{i}"] if length == 2 else [f"conv_out_{i}"]
    return inputs, outputs


def graph_names(kind, length, metadata):
    if kind == "diar_head":
        return ["encoder_features"], ["speaker_probs"]
    if kind == "llm":
        return mtp_graph_names(metadata, length)
    if kind == "diar_streaming":
        return ["stacked_mel", "attention_mask", "silence_mask"], ["encoder_features"]
    if kind == "timestamp_head":
        return ["asr_features", "attention_mask"], ["ctc_logits"]
    if kind == "fusion":
        return ["asr_features", "speaker_embedding"], ["audio_embeddings"]
    return ["stacked_mel", "attention_mask"], ["encoder_features"]


def encoder_config(metadata, kind):
    audio = metadata["audio"]
    c = audio["asr_config"] if kind == "asr_encoder" else audio["diarization_config"]["audio_config"]
    dim = c["hidden_size"] // c["num_attention_heads"]
    rotary = int(dim * c["rope_parameters"]["partial_rotary_factor"])
    if dim % 64 or rotary % 64 or c["subsampling_factor"] != 8 or c["num_mel_bins"] != 128:
        raise ValueError("Unsupported audio head dimensions or feature stacking")
    return c
