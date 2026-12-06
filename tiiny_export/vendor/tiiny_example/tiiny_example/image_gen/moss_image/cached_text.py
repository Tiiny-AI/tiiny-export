"""Prompt-local orchestration around the fixed-shape cached text graph."""

import numpy as np


class PrefillTextSession:
    """LLM-style prefill: device-resident KV/GDN state and all-token features."""

    def __init__(self, session):
        self.model = session.model
        self.sdk_input_names = session.sdk_input_names
        self.input_names = ["inputs_embeds", "linear_attn_mask", "cos", "sin"]
        self.output_names = ["text_features"]
        self.embeds_name = self.sdk_input_names[0]
        self.chunk_length = self.model.get_input_info(self.embeds_name).shape[1]
        self.cache_names = [
            name
            for name in self.sdk_input_names
            if "kcache_input" in name
            or "vcache_input" in name
            or name.startswith(("past_conv_cache_", "past_recurrent_state_"))
        ]
        keys = [name for name in self.cache_names if "kcache_input" in name]
        self.capacity = self.model.get_input_info(keys[0]).shape[2]
        self.conv_names = [name for name in self.cache_names if name.startswith("past_conv_cache_")]

    def _set(self, name, value):
        info = self.model.get_input_info(name)
        value = np.ascontiguousarray(value, dtype=info.dtype)
        if tuple(value.shape) != tuple(info.shape):
            raise ValueError(f"{name}: {value.shape} != {tuple(info.shape)}")
        self.model.set_input(name, value)

    def __call__(self, **inputs):
        bucket = inputs["inputs_embeds"].shape[1]
        length = int(np.count_nonzero(inputs["linear_attn_mask"][0]))
        if not 0 < length <= self.capacity:
            raise ValueError(f"Text length {length} must fit capacity {self.capacity}")
        if not np.all(inputs["linear_attn_mask"][0, :length] == 1):
            raise ValueError("Cached text prefill requires a contiguous valid-token prefix")
        # set_input can replace the device allocation; bind convolution outputs
        # after resetting so they update this prompt's buffers, not an old buffer.
        for name in self.cache_names:
            info = self.model.get_input_info(name)
            self._set(name, np.zeros(tuple(info.shape), dtype=info.dtype))
        for name in self.conv_names:
            output_name = name.replace("past_conv_cache_", "conv_cache_out_")
            self.model.set_dev_output(output_name, self.model.get_dev_input(name))
        features = []
        for offset in range(0, length, self.chunk_length):
            valid = min(self.chunk_length, length - offset)
            end = offset + valid
            embeds = np.pad(inputs["inputs_embeds"][:, offset:end], ((0, 0), (0, self.chunk_length - valid), (0, 0)))
            query_positions = offset + np.arange(self.chunk_length)
            keys = np.arange(self.capacity)
            visible = (keys[None] <= query_positions[:, None]) & (keys[None] < end)
            mask = np.where(visible, np.float16(0), np.float16(-np.inf))[None, None]
            valid_mask = (np.arange(self.chunk_length) < valid).astype(np.float16)[None]
            self._set(self.embeds_name, embeds)
            self._set("attention_mask", mask)
            self._set("linear_attn_mask", valid_mask)
            self._set(
                "cos",
                np.pad(
                    inputs["cos"][:, :, offset:end],
                    ((0, 0), (0, 0), (0, self.chunk_length - valid), (0, 0)),
                    constant_values=1,
                ),
            )
            self._set(
                "sin", np.pad(inputs["sin"][:, :, offset:end], ((0, 0), (0, 0), (0, self.chunk_length - valid), (0, 0)))
            )
            self._set("valid_length", np.asarray([offset], dtype=np.int32))
            self._set("current_length", np.asarray([valid], dtype=np.int32))
            self.model.run()
            self.model.sync()
            features.append(self.model.get_output("text_features").numpy()[:, :valid].copy())
        features = np.concatenate(features, axis=1)
        return {"text_features": np.pad(features, ((0, 0), (0, bucket - length), (0, 0)))}
