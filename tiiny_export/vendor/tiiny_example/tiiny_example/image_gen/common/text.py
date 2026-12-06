"""Token lookup and the fixed text graph used by FLUX, Z-Image, Krea and ERNIE."""

import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .tensors import pad_tokens


def load_embedding(path):
    return next(iter(load_file(str(path)).values()))


def load_scheduler(path):
    import diffusers

    config = json.loads(path.read_text())
    return getattr(diffusers, config["_class_name"]).from_config(config)


def _craft_ports_path(hmm_path: str | Path) -> Path | None:
    path = Path(hmm_path)
    stem = path.name.removesuffix("_graph.strip.hmm").removesuffix("_graph.hmm").removesuffix(".hmm")
    candidate = path.parent / "ports" / f"{stem}.json"
    return candidate if candidate.is_file() else None


class TextEncoder:
    def __init__(self, tokenizer, embedding, graph, max_tokens, *, cached=False):
        self.tokenizer = tokenizer
        self.embedding = embedding.half()
        self.graph = graph
        self.max_tokens = max_tokens
        self.cached = cached
        ports_path = _craft_ports_path(graph.path) if cached else None
        if ports_path is not None:
            self.chunk = int(json.loads(ports_path.read_text())["shape"][1])
        else:
            self.chunk = graph.input_shapes[0][1]

    def encode(self, text):
        ids = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_tokens).input_ids
        ports_path = _craft_ports_path(self.graph.path) if self.cached else None
        if ports_path is not None:
            from tiiny_example.common.session import CraftSession, load_session, load_tcim

            tcim = load_tcim()
            manager = tcim.runtime.WeightManager(0)
            package = tcim.runtime.WeightPackage(self.graph.weights)
            package.install(manager, package.hashes)
            session = None
            outputs = []
            try:
                session = load_session(self.graph.path, manager, ports_path=ports_path, tcim=tcim)
                if isinstance(session, CraftSession):
                    session.reset_caches()
                for offset in range(0, ids.shape[1], self.chunk):
                    tokens = ids[:, offset : offset + self.chunk]
                    embeds = pad_tokens(F.embedding(tokens, self.embedding), self.chunk)
                    out = session.forward(
                        [
                            embeds,
                            torch.tensor([offset], dtype=torch.int32),
                            torch.tensor([tokens.shape[1]], dtype=torch.int32),
                        ]
                    )
                    outputs.append(out[0][:, : tokens.shape[1]].float().clone())
            finally:
                session = None
                gc.collect()
                try:
                    package.uninstall(manager, package.hashes)
                except Exception:
                    pass
                try:
                    package.close()
                except Exception:
                    pass
            return torch.cat(outputs, dim=1)

        graph = self.graph.load()
        outputs = []
        try:
            for offset in range(0, ids.shape[1], self.chunk):
                tokens = ids[:, offset : offset + self.chunk]
                embeds = pad_tokens(F.embedding(tokens, self.embedding), self.chunk)
                if self.cached:
                    out = graph(
                        embeds,
                        torch.tensor([offset], dtype=torch.int32),
                        torch.tensor([tokens.shape[1]], dtype=torch.int32),
                    )
                else:
                    out = graph(embeds)
                outputs.append(out[0][:, : tokens.shape[1]])
        finally:
            graph.close()
        return torch.cat(outputs, dim=1)
