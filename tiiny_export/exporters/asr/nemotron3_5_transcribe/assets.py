# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified: checkpoint sidecars and speaker kernel; see NOTICE.txt.
"""Runtime tensor sidecars extracted without materializing the decoder weights."""

import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from .checkpoint import Checkpoint
from .metadata import read_metadata


def save_runtime_assets(model_dir, output_dir):
    cp, metadata = Checkpoint(model_dir), read_metadata(model_dir)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    save_file({"weight": cp.tensor("backbone.embeddings.weight", torch.float16)}, root / "token_embedding.safetensors")
    weights = {}
    for leaf in ("weight", "bias"):
        weights["diar_norm." + leaf] = cp.tensor("perception.encoder.diar_norm." + leaf)
    weights["window"] = cp.tensor("perception.preprocessor.featurizer.window")
    weights["mel_filters"] = cp.tensor("perception.preprocessor.featurizer.fb")
    width = metadata["audio"]["asr_config"]["hidden_size"]
    angles = torch.arange(8)[:, None] * torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
    kernel = torch.empty(8, width)
    kernel[:, 0::2], kernel[:, 1::2] = angles.sin(), angles.cos()
    weights["speaker_kernel"] = kernel
    save_file(weights, root / "audio_runtime.safetensors")
    config = json.loads((Path(model_dir) / "config.json").read_text())
    (root / "timestamp_config.json").write_text(
        json.dumps(config["ctc_timestamps"], ensure_ascii=False, indent=2) + "\n"
    )
    tokenizer_root = root / "alignment_tokenizer"
    tokenizer_root.mkdir(exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(Path(model_dir) / "alignment_tokenizer" / name, tokenizer_root / name)
