"""Checkpoint namespace adapter; large matrices are loaded directly in FP16."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


class _SafetensorsCheckpoint:
    def __init__(self, model_dir: str):
        self.root = Path(model_dir)
        index = self.root / "model.safetensors.index.json"
        self.files = json.loads(index.read_text())["weight_map"] if index.exists() else None

    def tensor(self, name: str, dtype=torch.float32) -> torch.Tensor:
        filename = self.files[name] if self.files is not None else "model.safetensors"
        with safe_open(self.root / filename, framework="pt", device="cpu") as f:
            return f.get_tensor(name).to(dtype).contiguous()

    def has(self, name: str) -> bool:
        if self.files is not None:
            return name in self.files
        with safe_open(self.root / "model.safetensors", framework="pt", device="cpu") as f:
            return name in f.keys()

    def linear(self, prefix: str) -> torch.nn.Linear:
        weight = self.tensor(prefix + ".weight")
        bias = self.tensor(prefix + ".bias") if self.has(prefix + ".bias") else None
        module = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device="meta")
        module.weight = torch.nn.Parameter(weight, requires_grad=False)
        if bias is not None:
            module.bias = torch.nn.Parameter(bias, requires_grad=False)
        return module


class Checkpoint(_SafetensorsCheckpoint):
    @staticmethod
    def key(name):
        name = name.replace("backbone.layers.", "llm.model.layers.")
        name = name.replace("backbone.norm_f.", "llm.model.norm.")
        name = name.replace("backbone.embeddings.", "llm.model.embed_tokens.")
        if name.startswith("lm_head."):
            name = "llm." + name
        for leaf in ("A_log", "D", "dt_bias"):
            if name.endswith(".mixer." + leaf):
                name = name.removesuffix(leaf) + "_fp32_params." + leaf
        return name

    def tensor(self, name, dtype=torch.float32):
        return super().tensor(self.key(name), dtype)

    def has(self, name):
        return super().has(self.key(name))

    def linear(self, prefix):
        weight = self.tensor(prefix + ".weight", torch.float16)
        bias = self.tensor(prefix + ".bias", torch.float16) if self.has(prefix + ".bias") else None
        layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device="meta")
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)
        if bias is not None:
            layer.bias = torch.nn.Parameter(bias, requires_grad=False)
        return layer

    def layer_norm(self, prefix, width):
        layer = torch.nn.LayerNorm(width, eps=1e-5, device="meta")
        layer.weight = torch.nn.Parameter(self.tensor(prefix + ".weight"), requires_grad=False)
        layer.bias = torch.nn.Parameter(self.tensor(prefix + ".bias"), requires_grad=False)
        return layer
