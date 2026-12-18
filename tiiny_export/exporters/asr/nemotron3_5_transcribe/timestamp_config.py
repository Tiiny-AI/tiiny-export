"""Checkpoint and runtime contracts for the optional word-timestamp encoder."""

import json
from pathlib import Path


def read_timestamp_config(model_dir):
    root = json.loads((Path(model_dir) / "config.json").read_text())
    c = dict(root["word_timestamp_config"])
    decoder = root["ctc_timestamps"]["decoder_config"]
    width, heads = c["hidden_size"], c["num_attention_heads"]
    if (
        width <= 0
        or width != root["audio_config"]["asr_config"]["hidden_size"]
        or root["audio_config"]["asr_config"]["subsampling_factor"] != 8
        or width % 64
        or heads <= 0
        or width % heads
        or (width // heads) % 2
        or c["num_key_value_heads"] != heads
        or c["upsampling_factor"] != 2
        or c["hidden_act"] != "gelu"
        or c["intermediate_size"] <= 0
        or c["intermediate_size"] % 64
        or c["num_hidden_layers"] != 2
        or c["vocab_size"] <= 1
        or c["blank_token_id"] != c["vocab_size"] - 1
        or decoder["feat_in"] != width
        or decoder["num_classes"] + 1 != c["vocab_size"]
        or decoder["n_heads"] != heads
        or decoder["n_layers"] != c["num_hidden_layers"]
        or decoder["upsampling_mode"] != "conv_transpose"
        or not decoder["pre_block_norm"]
        or not decoder["qk_norm"]
        or decoder["attn_mode"] != "full"
        or not decoder["residual"]
    ):
        raise ValueError("Unsupported word-timestamp head configuration")
    rotary = int(width // heads * c["rope_parameters"]["partial_rotary_factor"])
    if (
        rotary <= 0
        or rotary % 2
        or rotary > width // heads
        or c["rope_parameters"].get("rope_type", "default") != "default"
    ):
        raise ValueError("Unsupported word-timestamp RoPE configuration")
    c["padded_vocab_size"] = (c["vocab_size"] + 63) // 64 * 64
    c["padded_head_dim"] = (width // heads + 63) // 64 * 64
    return c
