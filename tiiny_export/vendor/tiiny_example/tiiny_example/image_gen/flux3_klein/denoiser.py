"""Compact FLUX 3 split DiT routing with optional tokenwise output chunks."""

from collections.abc import Callable, Sequence
from itertools import pairwise

import torch

from tiiny_example.common.logging import get_logger

from .preprocessing import (
    flow_schedule,
    image_ids,
    key_mask,
    rope_from_ids,
    timestep_frequency,
)


logger = get_logger(__name__)


class Denoiser:
    """Request-local ABI-v4 routing and compact packing for five independent graphs.

    ``run_component(component, bucket, inputs)`` returns a dictionary keyed by the
    graph's published output names. The bucket includes its manifest-selected HMM
    path. No backend, model loading or persistent condition cache is assumed here.
    """

    def __init__(
        self,
        config: dict,
        run_component: Callable,
        projected_text: torch.Tensor,
        *,
        width: int,
        height: int,
        references: Sequence[tuple[torch.Tensor, int, int]] = (),
    ):
        if config.get("abi_version") not in (4, 5) or "split_transformer" not in config:
            raise ValueError("Denoiser requires an ABI-v4 or ABI-v5 split package; monolithic HMMs cannot be reused")
        split = config["split_transformer"]
        self.dynamic = split.get("execution") == "dynamic_prefix_v1"
        if split.get("mode_slots") != 64 or split.get("token_order") != ["image", "reference", "text"]:
            raise ValueError("Unsupported split modality layout")
        self.run_component = run_component
        self.hidden = config["transformer"]["hidden_size"]
        self.dtype = {"float16": torch.float16, "float32": torch.float32}[config["graph_io_dtype"]]
        self.image_tokens = image_ids(height, width).shape[0]
        if projected_text.ndim != 3 or projected_text.shape[0] != 1 or projected_text.shape[2] != self.hidden:
            raise ValueError(f"Projected text must have shape [1, length, {self.hidden}]")
        text_length = projected_text.shape[1]
        if not 0 < text_length <= config["text_encoder"]["max_text_tokens"]:
            raise ValueError("Projected text exceeds the declared text budget, or is empty")
        if not torch.isfinite(projected_text).all():
            raise ValueError("Projected text must be finite")
        if len(references) > config["image_condition"]["max_reference_images"]:
            raise ValueError("Too many reference images")
        reference_tokens, reference_ids = [], []
        for index, (tensor, ref_width, ref_height) in enumerate(references):
            ids = image_ids(ref_height, ref_width, index)
            if tensor.shape != (1, ids.shape[0], 128):
                raise ValueError("Reference latent shape does not match its image dimensions")
            if not torch.isfinite(tensor).all():
                raise ValueError("Reference latents must be finite")
            reference_tokens.append(tensor.detach().cpu().to(self.dtype))
            reference_ids.append(ids)
        reference_length = sum(tensor.shape[1] for tensor in reference_tokens)
        if reference_length > config["image_condition"]["aggregate_reference_tokens"]:
            raise ValueError("References exceed the aggregate reference budget")
        lengths = {"image": self.image_tokens, "reference": reference_length, "text": text_length}
        ids = {"image": image_ids(height, width), "text": torch.zeros(text_length, 4)}
        ids["text"][:, 3] = torch.arange(text_length)
        if references:
            ids["reference"] = torch.cat(reference_ids)
        self.buckets = {}
        self.inputs = {}
        self.lengths = lengths
        packed_ids = []
        offset = 0
        valid = sum(lengths.values())
        self.buckets["joint"] = self._bucket(split["buckets"]["joint"], valid, "joint")
        output_chunk = split.get("output_chunk_tokens")
        if output_chunk is not None and (not isinstance(output_chunk, int) or output_chunk <= 0 or output_chunk % 64):
            raise ValueError("output_chunk_tokens must be a positive multiple of 64")
        output_length = self.image_tokens if output_chunk is None else min(self.image_tokens, output_chunk)
        self.buckets["output"] = self._bucket(split["buckets"]["output"], output_length, "output")
        if output_chunk is not None and self.buckets["output"]["tokens"] > output_chunk:
            raise ValueError("No output bucket fits within output_chunk_tokens")
        joint_capacity = self.buckets["joint"]["tokens"]
        selector = torch.zeros(1, joint_capacity, 64, dtype=self.dtype)
        for slot, part in enumerate(("image", "reference", "text")):
            length = lengths[part]
            if not length:
                continue
            bucket = self._bucket(split["buckets"][part], length, part)
            self.buckets[part] = bucket
            capacity = bucket["tokens"]
            positions = torch.zeros(capacity, 4)
            positions[:length] = ids[part]
            cosine, sine = rope_from_ids(positions, dtype=self.dtype)
            tokens = torch.zeros(1, capacity, self.hidden if part == "text" else 128, dtype=self.dtype)
            if part == "text":
                tokens[:, :length] = projected_text.detach().cpu().to(self.dtype)
            elif part == "reference":
                tokens[:, :length] = torch.cat(reference_tokens, 1)
            part_inputs = {
                "tokens": tokens,
                "rope_cos": cosine,
                "rope_sin": sine,
                "attention_mask": key_mask(capacity, length, dtype=self.dtype),
            }
            if self.dynamic:
                part_inputs["active_tokens"] = torch.tensor([length], dtype=torch.int32)
            self.inputs[part] = part_inputs
            selector[:, offset : offset + length, slot] = 1
            offset += length
            packed_ids.append(ids[part])
        positions = torch.zeros(joint_capacity, 4)
        positions[:valid] = torch.cat(packed_ids)
        cosine, sine = rope_from_ids(positions, dtype=self.dtype)
        self.joint_inputs = dict(
            hidden_states=torch.zeros(1, joint_capacity, self.hidden, dtype=self.dtype),
            rope_cos=cosine,
            rope_sin=sine,
            attention_mask=key_mask(joint_capacity, valid, dtype=self.dtype),
            mode_selector=selector,
            **{name: torch.zeros(1, 64, self.hidden, dtype=self.dtype) for name in ("shift", "scale", "gate")},
        )
        if self.dynamic:
            self.joint_inputs["active_tokens"] = torch.tensor([valid], dtype=torch.int32)
        self.output_hidden = torch.zeros(1, self.buckets["output"]["tokens"], self.hidden, dtype=self.dtype)

    @staticmethod
    def _bucket(buckets: list[dict], length: int, part: str) -> dict:
        capacities = [item["tokens"] for item in buckets]
        if capacities != sorted(set(capacities)) or any(n <= 0 or n % 64 for n in capacities):
            raise ValueError(f"Invalid split {part} bucket capacities")
        for item in buckets:
            if length <= item["tokens"]:
                return item
        raise ValueError(f"No split {part} capacity covers {length} tokens")

    def _run(self, part: str, inputs: dict, shapes: dict, *, valid_tokens: dict[str, int] | None = None) -> dict:
        bucket = self.buckets[part]
        outputs = self.run_component(bucket["component"], bucket, inputs)
        valid_tokens = valid_tokens or {}
        for name, shape in shapes.items():
            if name not in outputs or not isinstance(outputs[name], torch.Tensor) or outputs[name].shape != shape:
                raise ValueError(f"Split {part} graph must return {name} with shape {shape}")
            tensor = outputs[name]
            limit = valid_tokens.get(name) if self.dynamic else None
            checked = tensor[:, :limit] if limit is not None else tensor
            if not torch.isfinite(checked).all():
                raise FloatingPointError(f"Nonfinite split {part} output: {name}")
        # Own the outputs before another backend call can reuse its buffers.
        return {name: outputs[name].detach().to(device="cpu", dtype=self.dtype).clone() for name in shapes}

    def velocity(self, latents: torch.Tensor, current_time: float, target_time: float) -> torch.Tensor:
        if latents.shape != (1, self.image_tokens, 128) or not torch.isfinite(latents).all():
            raise ValueError("Latents must be finite and match the request image size")
        self.inputs["image"]["tokens"][:, : self.image_tokens] = latents.detach().cpu().to(self.dtype)
        frequency = timestep_frequency(torch.tensor([current_time, 0.0, target_time])).to(self.dtype)
        offset = 0
        time_vector = None
        # Each stream depends on target_time, so recompute it on every sampling step.
        for slot, part in enumerate(("image", "reference", "text")):
            length = self.lengths[part]
            if not length:
                continue
            inputs = dict(self.inputs[part], timestep_frequency=frequency)
            shapes = {"hidden_states": (1, self.buckets[part]["tokens"], self.hidden)}
            shapes.update({name: (1, 1, self.hidden) for name in ("shift", "scale", "gate", "time_vector")})
            output = self._run(part, inputs, shapes, valid_tokens={"hidden_states": length})
            self.joint_inputs["hidden_states"][:, offset : offset + length] = output["hidden_states"][:, :length]
            for name in ("shift", "scale", "gate"):
                self.joint_inputs[name][:, slot : slot + 1] = output[name]
            if part == "image":
                time_vector = output["time_vector"]
            offset += length
        capacity = self.buckets["joint"]["tokens"]
        joint = self._run(
            "joint",
            self.joint_inputs,
            {"hidden_states_out": (1, capacity, self.hidden)},
            valid_tokens={"hidden_states_out": sum(self.lengths.values())},
        )
        # The final head has only per-token normalization/projection; chunks
        # preserve its result without splitting attention in the early streams.
        output_capacity = self.buckets["output"]["tokens"]
        velocities = []
        for start in range(0, self.image_tokens, output_capacity):
            stop = min(start + output_capacity, self.image_tokens)
            self.output_hidden.zero_()
            self.output_hidden[:, : stop - start] = joint["hidden_states_out"][:, start:stop]
            output_inputs = {"hidden_states": self.output_hidden, "time_vector": time_vector}
            if self.dynamic:
                output_inputs["attention_mask"] = key_mask(output_capacity, stop - start, dtype=self.dtype)
                output_inputs["active_tokens"] = torch.tensor([stop - start], dtype=torch.int32)
            output = self._run(
                "output",
                output_inputs,
                {"velocity": (1, output_capacity, 128)},
                valid_tokens={"velocity": stop - start},
            )
            velocities.append(output["velocity"][:, : stop - start])
        return torch.cat(velocities, dim=1).contiguous()

    def denoise(
        self,
        latents: torch.Tensor,
        *,
        steps: int = 16,
        alpha: float = 6.93,
        progress: Callable[[int, int], None] | None = None,
    ) -> torch.Tensor:
        state = latents.detach().cpu().float().clone()
        self.sampling_state = state
        schedule = flow_schedule(steps, alpha)
        for index, (current, target) in enumerate(pairwise(schedule)):
            velocity = self.velocity(state, current.item(), target.item()).float()
            state += (target - current).item() * velocity
            if not torch.isfinite(state).all():
                raise FloatingPointError("Nonfinite split sampler state")
            if progress is not None:
                progress(index + 1, steps)
            else:
                logger.info("Denoise %d/%d", index + 1, steps)
        return state
