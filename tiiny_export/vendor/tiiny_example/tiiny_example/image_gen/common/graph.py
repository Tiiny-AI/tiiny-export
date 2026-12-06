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
        from tiiny_example.common.session import load_tcim

        tcim = load_tcim()

        self.path, self.weights = str(path), str(weights)
        info = json.loads(tcim.runtime.load_model_info(self.path))
        self.input_names = tuple(t["name"] for t in info["input"])
        self.input_shapes = tuple(tuple(t["shape"]) for t in info["input"])
        self.output_shapes = tuple(tuple(t["shape"]) for t in info["output"])
        self.input_dtypes = tuple(np.dtype(t["dtype"].lower()) for t in info["input"])
        self.output_names = tuple(t["name"] for t in info["output"])
        self.cache_names = tuple(n for n in self.input_names if "cache_input" in n)
        self.module = self.manager = self.package = None

    def load(self, manager=None, cache_source=None):
        from tiiny_example.common.session import load_tcim

        tcim = load_tcim()

        self.manager = manager if manager is not None else tcim.runtime.WeightManager(0)
        if manager is None:
            self.package = tcim.runtime.WeightPackage(self.weights)
            self.package.install(self.manager, self.package.hashes)
        option = tcim.runtime.Option(self.manager)
        if cache_source is not None:
            option.set_dummy_tensors(list(self.cache_names))
        self.module = tcim.runtime.load(self.path, option=option)
        if "sdk_scratch" in self.input_names:
            idx = self.input_names.index("sdk_scratch")
            self.module.set_input(
                "sdk_scratch",
                np.zeros(self.input_shapes[idx], dtype=self.input_dtypes[idx]),
            )
        if cache_source is not None:
            for name in self.cache_names:
                src_tensor = cache_source.module.get_dev_input(name)
                try:
                    self.module.set_dev_input(name, src_tensor)
                except tcim.runtime.StatusError:
                    target_info = self.module.get_input_info(name)
                    if (
                        tuple(src_tensor.info.shape) != tuple(target_info.shape)
                        or src_tensor.info.dtype != target_info.dtype
                        or src_tensor.info.mem_size != target_info.mem_size
                    ):
                        raise
                    alias = tcim.runtime.Tensor(
                        tensor=tcim.runtime.pytcim.Tensor(target_info._info, src_tensor._tensor.buffer())
                    )
                    self.module.set_dev_input(name, alias)
        return self

    def __call__(self, *inputs):
        for name, dtype, value in zip(self.input_names, self.input_dtypes, inputs):
            if isinstance(value, torch.Tensor):
                value = value.detach()
                value = value.float().numpy() if value.dtype == torch.bfloat16 else value.numpy()
            self.module.set_input(name, np.ascontiguousarray(value, dtype=dtype))
        self.module.run()
        self.module.sync()
        # Clone because the next graph invocation reuses these device output buffers.
        return [torch.from_numpy(self.module.get_output(n).numpy()).float().clone() for n in self.output_names]

    def close(self):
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
