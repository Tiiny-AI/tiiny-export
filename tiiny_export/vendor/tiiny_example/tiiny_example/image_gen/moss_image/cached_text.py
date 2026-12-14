"""Prompt-local orchestration around the fixed-shape cached text graph."""

import torch
import torch.nn.functional as F


class PrefillTextSession:
    """LLM-style prefill: device-resident KV/GDN state and all-token features."""

    def __init__(self, session):
        self.session = session
        self.input_names = ["inputs_embeds", "linear_attn_mask", "cos", "sin"]
        self.output_names = ["text_features"]
        self.embeds_name = session.input_names[0]
        self.chunk_length = session.input_shape(self.embeds_name)[1]
        self.cache_names = [
            name
            for name in session.input_names
            if "kcache_input" in name
            or "vcache_input" in name
            or name.startswith(("past_conv_cache_", "past_recurrent_state_"))
        ]
        keys = [name for name in self.cache_names if "kcache_input" in name]
        self.capacity = session.input_shape(keys[0])[2]
        self.session.configure_state(
            {
                name: name.replace("past_conv_cache_", "conv_cache_out_")
                for name in self.cache_names
                if name.startswith("past_conv_cache_")
            }
        )

    def run_named(self, inputs):
        bucket = inputs["inputs_embeds"].shape[1]
        length = int(torch.count_nonzero(inputs["linear_attn_mask"][0]))
        if not 0 < length <= self.capacity:
            raise ValueError(f"Text length {length} must fit capacity {self.capacity}")
        if not torch.all(inputs["linear_attn_mask"][0, :length] == 1):
            raise ValueError("Cached text prefill requires a contiguous valid-token prefix")
        for name in self.cache_names:
            self.session.zero_input(name)
        features = []
        for offset in range(0, length, self.chunk_length):
            valid = min(self.chunk_length, length - offset)
            end = offset + valid
            embeds = F.pad(inputs["inputs_embeds"][:, offset:end], (0, 0, 0, self.chunk_length - valid))
            query_positions = offset + torch.arange(self.chunk_length)
            keys = torch.arange(self.capacity)
            visible = (keys[None] <= query_positions[:, None]) & (keys[None] < end)
            mask = torch.where(visible, 0.0, -torch.inf).half()[None, None]
            valid_mask = (torch.arange(self.chunk_length) < valid).half()[None]
            self.session.set_input(self.embeds_name, embeds)
            self.session.set_input("attention_mask", mask)
            self.session.set_input("linear_attn_mask", valid_mask)
            self.session.set_input(
                "cos",
                F.pad(
                    inputs["cos"][:, :, offset:end],
                    (0, 0, 0, self.chunk_length - valid),
                    value=1,
                ),
            )
            self.session.set_input("sin", F.pad(inputs["sin"][:, :, offset:end], (0, 0, 0, self.chunk_length - valid)))
            self.session.set_input("valid_length", torch.as_tensor([offset], dtype=torch.int32))
            self.session.set_input("current_length", torch.as_tensor([valid], dtype=torch.int32))
            self.session.run()
            self.session.sync()
            features.append(self.session.output("text_features")[:, :valid])
        features = torch.cat(features, dim=1)
        return {"text_features": F.pad(features, (0, 0, 0, bucket - length))}

    def close(self) -> None:
        self.session.close()
