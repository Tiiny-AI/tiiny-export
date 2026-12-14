"""Token lookup and the fixed text graph used by FLUX, Z-Image, Krea and ERNIE."""

from contextlib import closing

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from tiiny_example.common.runtime.weights import installed_weights

from .tensors import pad_tokens


def load_embedding(path):
    return next(iter(load_file(str(path)).values()))


class TextEncoder:
    def __init__(self, tokenizer, embedding, graph, max_tokens, *, cached=False):
        self.tokenizer = tokenizer
        self.embedding = embedding.half()
        self.graph = graph
        self.max_tokens = max_tokens
        self.cached = cached
        self.ports_path = ports_path = graph.ports_path if cached else None
        if ports_path is not None:
            self.chunk = int(graph.ports.metadata["shape"][1])
        else:
            self.chunk = graph.input_shapes[0][1]

    def encode(self, text):
        ids = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_tokens).input_ids
        ports_path = self.ports_path
        if ports_path is not None:
            import tiiny_runtime

            from tiiny_example.common.runtime.craft import CraftSession, load_session

            outputs = []
            with (
                closing(tiiny_runtime.WeightManager(0)) as manager,
                installed_weights(self.graph.weights, manager),
                load_session(self.graph.path, manager, ports_path=ports_path) as session,
            ):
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
            return torch.cat(outputs, dim=1)

        outputs = []
        with self.graph as graph:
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
        return torch.cat(outputs, dim=1)
