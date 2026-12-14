"""
A fixed exported graph: metadata is read once; device resources are opened per stage.
"""

import gc
import json
from dataclasses import dataclass

import numpy as np
import torch


class Graph:
    def __init__(self, path, weights):
        import tiiny_runtime

        self.path, self.weights = str(path), str(weights)
        info = json.loads(tiiny_runtime.load_model_info(self.path))
        self.input_names = tuple(t["name"] for t in info["input"])
        self.input_shapes = tuple(tuple(t["shape"]) for t in info["input"])
        self.output_shapes = tuple(tuple(t["shape"]) for t in info["output"])
        self.input_dtypes = tuple(np.dtype(t["dtype"].lower()) for t in info["input"])
        self.output_names = tuple(t["name"] for t in info["output"])
        self.cache_names = tuple(n for n in self.input_names if "cache_input" in n)
        self.module = self.manager = self.package = None

    def load(self, manager=None, cache_source=None):
        import tiiny_runtime

        self.manager = manager if manager is not None else tiiny_runtime.WeightManager(0)
        if manager is None:
            self.package = tiiny_runtime.WeightPackage(self.weights)
            self.package.install(self.manager, self.package.hashes)
        option = tiiny_runtime.Option(self.manager)
        if cache_source is not None:
            option.set_dummy_tensors(list(self.cache_names))
        self.module = tiiny_runtime.load(self.path, option=option)
        if "sdk_scratch" in self.input_names:
            self.module.zero_input("sdk_scratch")
        if cache_source is not None:
            for name in self.cache_names:
                self.module.set_dev_input(name, cache_source.module.get_dev_input(name))
        return self

    def __call__(self, *inputs):
        for name, dtype, value in zip(self.input_names, self.input_dtypes, inputs):
            if isinstance(value, torch.Tensor):
                value = value.detach()
                value = value.float().numpy() if value.dtype == torch.bfloat16 else value.numpy()
            self.module.set_input(name, np.ascontiguousarray(value, dtype=dtype))
        self.module.run()
        self.module.sync()
        return [torch.from_numpy(self.module.get_output(n).numpy()).float() for n in self.output_names]

    def close(self):
        if self.module is not None:
            self.module.close()
            self.module = None
        gc.collect()
        if self.package is not None:
            try:
                self.package.uninstall(self.manager, self.package.hashes)
            except Exception:
                pass
            try:
                self.package.close()
            except Exception:
                pass
            self.package = None
        self.manager = None


@dataclass
class TokenBucket:
    tokens: int
    graph: Graph
    dynamic_tokens: bool = False
    token_order: tuple[str, ...] = ()


def select_bucket(buckets, tokens):
    return next(b for b in buckets if tokens <= b.tokens)
