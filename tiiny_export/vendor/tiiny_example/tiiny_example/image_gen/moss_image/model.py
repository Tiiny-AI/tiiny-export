"""Schema 3 static-graph execution with CPU Euler/CFG orchestration."""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoTokenizer

from tiiny_example.common.logging import get_logger

from .cached_text import PrefillTextSession
from .preprocessing import TimestepEmbedding, dit_rope, schedule, text_encoder_inputs
from .resolution import resolve_image_size
from .tiled_vae import select_vae_tile, tiled_decode


logger = get_logger(__name__)


class HMMSession:
    def __init__(self, path, weight_manager):
        from tiiny_example.common.session import load_tcim

        tcim = load_tcim()

        self.path = str(path)
        self.model = tcim.runtime.load(self.path, option=tcim.runtime.Option(weight_manager))
        raw_inputs = [self.model.get_input_name(i) for i in range(self.model.get_num_inputs())]
        for name in raw_inputs:
            if name == "sdk_scratch":
                info = self.model.get_input_info(name)
                self.model.set_input(name, np.zeros(tuple(info.shape), dtype=np.dtype(info.dtype)))
        self.sdk_input_names = [name for name in raw_inputs if name != "sdk_scratch"]
        self.input_names = list(self.sdk_input_names)
        self.output_names = [self.model.get_output_name(i) for i in range(self.model.get_num_outputs())]
        if "text_features" in self.output_names and self.input_names[0] == "input_1":
            self.input_names[0] = "inputs_embeds"

    def __call__(self, **inputs):
        for name, sdk_name in zip(self.input_names, self.sdk_input_names):
            info = self.model.get_input_info(sdk_name)
            value = np.ascontiguousarray(inputs[name], dtype=info.dtype)
            if tuple(value.shape) != tuple(info.shape):
                raise ValueError(f"{Path(self.path).name}: {name}: {value.shape} != {tuple(info.shape)}")
            self.model.set_input(sdk_name, value)
        self.model.run()
        self.model.sync()
        return {name: self.model.get_output(name).numpy().copy() for name in self.output_names}


def load_session(path, weight_manager):
    session = HMMSession(path, weight_manager)
    if any("kcache_input" in name for name in session.input_names):
        return PrefillTextSession(session)
    return session


def _sinusoidal_time_features(timestep, dim=256):
    half = dim // 2
    frequency = 10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)
    phase = torch.tensor(float(timestep), dtype=torch.float64) * frequency
    return torch.cat((phase.cos(), phase.sin()), -1).float()[None].half().numpy()


def _craft_joint_inputs(context, valid_length, latent_height, latent_width, max_h, max_w, joint_length, dim):
    image_tokens = latent_height * latent_width
    positions = np.zeros((joint_length, 4), dtype=np.int32)
    h_idx = np.arange(image_tokens, dtype=np.int32) // latent_width
    w_idx = np.arange(image_tokens, dtype=np.int32) % latent_width
    positions[:image_tokens, 1] = valid_length
    positions[:image_tokens, 2] = 2 * h_idx - (latent_height - 1) + (max_h - 1)
    positions[:image_tokens, 3] = 2 * w_idx - (latent_width - 1) + (max_w - 1)
    text_idx = np.arange(valid_length, dtype=np.int32)
    positions[image_tokens : image_tokens + valid_length, 1] = text_idx
    positions[image_tokens : image_tokens + valid_length, 2] = max_h - 1
    positions[image_tokens : image_tokens + valid_length, 3] = max_w - 1

    text_tokens = np.zeros((1, joint_length, dim), dtype=np.float16)
    text_tokens[0, image_tokens : image_tokens + valid_length] = context[0, :valid_length]
    image_mask = np.zeros((1, joint_length, 1), dtype=np.float16)
    image_mask[0, :image_tokens, 0] = np.float16(1.0)
    joint_mask = np.full((1, 1, 1, joint_length), np.float16(-65504.0), dtype=np.float16)
    joint_mask[0, 0, 0, : image_tokens + valid_length] = np.float16(0.0)
    return text_tokens, image_mask, positions, joint_mask


class MOSSImageModel:
    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        self.root = Path(model_dir)
        self.config = json.loads((self.root / "config.json").read_text())
        self.layout = self.config.get("dit", {}).get("layout")
        if self.config.get("schema_version") != 3 or self.layout not in ("joint_tokens", "image_text_tokens"):
            raise ValueError("MOSS Image runtime requires a schema 3 package")
        if self.config.get("weight_owners"):
            raise ValueError("MOSS Image runtime requires weight_manifests or self-contained HMM graphs")
        resolve_image_size(self.config)
        from tiiny_example.common.session import load_tcim

        tcim = load_tcim()

        self.text_config = json.loads((self.root / self.config["text_config"]).read_text())
        self.tokenizer = AutoTokenizer.from_pretrained(self.root / self.config["tokenizer"], local_files_only=True)
        emb_path = self.root / self.config["token_embedding"]
        if emb_path.suffix == ".safetensors":
            from ..common.text import load_embedding

            self.embedding = load_embedding(emb_path).half().numpy()
        else:
            self.embedding = np.load(emb_path, mmap_mode="r")
        time_emb_rel = self.config.get("time_embedding")
        self.time_embedding = TimestepEmbedding(self.root / time_emb_rel) if time_emb_rel else None
        self.weight_manifests = self.config.get("weight_manifests") or {}
        self.weight_manager = weight_manager if weight_manager is not None else tcim.runtime.WeightManager(0)
        self._weight_packages = []
        self._installed_weights = set()
        self.sessions = {}
        self.timings = {}
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.root, time.perf_counter() - started)

    def _ensure_weights(self, component):
        rel = self.weight_manifests.get(component)
        if not rel:
            return
        path = (self.root / rel).resolve()
        if path in self._installed_weights:
            return
        from tiiny_example.common.session import load_tcim

        tcim = load_tcim()
        pkg = tcim.runtime.WeightPackage(str(path))
        pkg.install(self.weight_manager, pkg.hashes)
        self._weight_packages.append(pkg)
        self._installed_weights.add(path)

    def _load(self, component, relative_path):
        if relative_path not in self.sessions:
            self._ensure_weights(component)
            logger.info("Loading %s", relative_path)
            self.sessions[relative_path] = load_session(self.root / relative_path, self.weight_manager)
        return self.sessions[relative_path]

    def _artifact_path(self, component, key):
        mapping = self.config["artifacts"][component]
        for candidate in (key, f"dynamic_{key}"):
            if candidate in mapping:
                return mapping[candidate]
        if len(mapping) == 1:
            return next(iter(mapping.values()))
        raise KeyError(f"Missing artifact {component}[{key!r}]")

    def _run(self, component, bucket=None, *, image_size=None, **inputs):
        if component == "vae":
            key = f"{image_size[0]}:{image_size[1]}"
        elif component == "text_encoder":
            key = str(self.config["text_encoder"]["input_sequence_length"])
        else:
            key = str(bucket)
        session = self._load(component, self._artifact_path(component, key))
        started = time.monotonic()
        result = session(**inputs)
        self.timings[component] = self.timings.get(component, 0.0) + time.monotonic() - started
        return result

    def encode_prompt(self, prompt):
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        ids = self.tokenizer(rendered, truncation=False)["input_ids"]
        maximum = max(self.config["text_lengths"])
        if len(ids) > maximum:
            raise ValueError(f"Prompt has {len(ids)} tokens including its template; maximum is {maximum}")
        bucket = next(length for length in sorted(self.config["text_lengths"]) if len(ids) <= length)
        inputs = text_encoder_inputs(ids, self.embedding, self.text_config, bucket)
        if self.layout == "image_text_tokens":
            key = str(self.config["text_encoder"]["input_sequence_length"])
            session = self._load("text_encoder", self._artifact_path("text_encoder", key))
            if isinstance(session, HMMSession):
                attn = np.full((1, 1, bucket, bucket), np.float16(-65504.0), dtype=np.float16)
                valid_cols = np.arange(bucket) < len(ids)
                rows = np.arange(bucket)[:, None]
                cols = np.arange(bucket)[None, :]
                attn[0, 0] = np.where((cols <= rows) & valid_cols[None, :], np.float16(0.0), np.float16(-65504.0))
                inputs["attention_mask"] = attn
                zero_states = {}
                for name in session.input_names:
                    if name.startswith("past_recurrent_state_"):
                        info = session.model.get_input_info(name)
                        key = (tuple(info.shape), np.dtype(info.dtype).str)
                        if key not in zero_states:
                            zero_states[key] = np.zeros(tuple(info.shape), dtype=np.dtype(info.dtype))
                        inputs[name] = zero_states[key]
            started = time.monotonic()
            out = session(**inputs)
            self.timings["text_encoder"] = self.timings.get("text_encoder", 0.0) + time.monotonic() - started
            features = out.get("text_tokens", out.get("text_features"))
            return features, len(ids), bucket
        features = self._run("text_encoder", **inputs)["text_features"]
        return features, len(ids), bucket

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        *,
        negative_prompt="",
        steps=None,
        guidance_scale=None,
        seed=42,
        initial_latents=None,
        width=None,
        height=None,
        vae_tile_size=None,
    ):
        """Generate at an exported width/height in output pixels; both overrides are required together."""
        started = time.perf_counter()
        self.timings = {}
        pixel_width, pixel_height = resolve_image_size(self.config, width, height)
        vae_settings = self.config["vae"]
        select_vae_tile(vae_settings, pixel_width, pixel_height, vae_tile_size)
        latent_height, latent_width = pixel_height // 16, pixel_width // 16
        image_length = latent_height * latent_width
        is_craft = self.layout == "image_text_tokens"
        image_bucket = None
        if not is_craft:
            image_bucket = next(
                (
                    size
                    for size in sorted(map(int, self.config["artifacts"]["image_projection"]))
                    if size >= image_length
                ),
                None,
            )
            if image_bucket is None:
                raise ValueError(f"No image-projection bucket fits {image_length} image tokens")
        settings = self.config["sampling"]
        steps = settings["steps"] if steps is None else steps
        guidance = settings["guidance_scale"] if guidance_scale is None else guidance_scale
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(guidance):
            raise ValueError("guidance_scale must be finite")
        contexts = [self.encode_prompt(prompt)]
        if guidance != 1.0:
            contexts.append(self.encode_prompt(negative_prompt))
        conditions = []
        max_h = max(int(size.split(":")[1]) // 16 for size in self.config["image_sizes"])
        max_w = max(int(size.split(":")[0]) // 16 for size in self.config["image_sizes"])
        active_tokens_input = self.config["dit"].get("active_tokens_input", "active_tokens")
        for context, length, bucket in contexts:
            valid_length = image_length + length
            joint_length = next(
                (size for size in sorted(self.config["dit"]["sequence_lengths"]) if size >= valid_length), None
            )
            if joint_length is None:
                raise ValueError(f"No DiT total-token bucket fits {image_length} image + {length} text tokens")
            if is_craft:
                text_tokens, image_mask, positions, joint_mask = _craft_joint_inputs(
                    context,
                    length,
                    latent_height,
                    latent_width,
                    max_h,
                    max_w,
                    joint_length,
                    self.config["dim"],
                )
                conditions.append(
                    (
                        joint_length,
                        text_tokens,
                        image_mask,
                        positions,
                        joint_mask,
                        np.asarray([valid_length], dtype=np.int32),
                    )
                )
                continue
            cos, sin = dit_rope(
                latent_height, latent_width, length, bucket, self.config["head_dim"], self.config["rope_base"]
            )
            text_mask = np.zeros((1, 1, 1, bucket), dtype=np.float16)
            text_mask[..., length:] = -np.inf
            text = self._run(
                "text_projection",
                bucket,
                encoder_hidden_states=context,
                cos=cos[:, image_length:],
                sin=sin[:, image_length:],
                text_attention_mask=text_mask,
            )
            context = text["text_tokens"][:, :length].copy()
            padding = ((0, 0), (0, joint_length - valid_length), (0, 0), (0, 0))
            cos = np.pad(cos[:, :valid_length], padding, constant_values=1)
            sin = np.pad(sin[:, :valid_length], padding)
            joint_mask = np.zeros((1, 1, 1, joint_length), dtype=np.float16)
            joint_mask[..., valid_length:] = -np.inf
            conditions.append((context, joint_length, cos, sin, joint_mask))
        shape = (1, self.config["latent_channels"], latent_height, latent_width)
        if initial_latents is None:
            gen = torch.Generator("cpu").manual_seed(seed)
            latents = torch.randn(shape, generator=gen, dtype=torch.float32).numpy()
        else:
            latents = np.asarray(initial_latents, dtype=np.float32).copy()
            if tuple(latents.shape) != shape:
                raise ValueError(f"Initial latent shape must be {shape}")
        timesteps, sigmas = schedule(
            steps, settings["shift"], settings["training_shift"], settings["num_train_timesteps"]
        )
        for index, timestep in enumerate(timesteps):
            latent_tokens = (
                latents.astype(np.float16).reshape(1, self.config["latent_channels"], image_length).transpose(0, 2, 1)
            )
            if is_craft:
                time_features = _sinusoidal_time_features(timestep)
                predictions = []
                for branch, cond in enumerate(conditions):
                    bucket, text_tokens, image_mask, positions, joint_mask, active_tokens = cond
                    uncond_skip = bool(branch and settings.get("uncond_skip_layers"))
                    component = "transformer_uncond" if uncond_skip else "transformer"
                    padded_latents = np.pad(latent_tokens, ((0, 0), (0, bucket - image_length), (0, 0)))
                    output = self._run(
                        component,
                        bucket,
                        image_latents=padded_latents,
                        text_tokens=text_tokens,
                        image_mask=image_mask,
                        position_ids=positions,
                        time_features=time_features,
                        joint_attention_mask=joint_mask,
                        **{active_tokens_input: active_tokens},
                    )["velocity_tokens"]
                    velocity = output[:, :image_length].transpose(0, 2, 1).astype(np.float32).reshape(shape)
                    if not np.isfinite(velocity).all():
                        raise FloatingPointError(f"Nonfinite DiT output at step {index}, branch {branch}")
                    predictions.append(velocity)
            else:
                time_embedding = self.time_embedding(timestep)
                latent_tokens = np.pad(latent_tokens, ((0, 0), (0, image_bucket - image_length), (0, 0)))
                img_out = self._run("image_projection", image_bucket, latent_tokens=latent_tokens)
                image = img_out["image_tokens"][:, :image_length]
                predictions = []
                for branch, (context, bucket, cos, sin, joint_mask) in enumerate(conditions):
                    component = "transformer_uncond" if branch and settings["uncond_skip_layers"] else "transformer"
                    joint = np.concatenate((image, context), axis=1)
                    joint = np.pad(joint, ((0, 0), (0, bucket - joint.shape[1]), (0, 0)))
                    output = self._run(
                        component,
                        bucket,
                        joint_tokens=joint,
                        time_embeds=time_embedding,
                        cos=cos,
                        sin=sin,
                        joint_attention_mask=joint_mask,
                    )["velocity_tokens"]
                    velocity = output[:, :image_length].transpose(0, 2, 1).astype(np.float32).reshape(shape)
                    if not np.isfinite(velocity).all():
                        raise FloatingPointError(f"Nonfinite DiT output at step {index}, branch {branch}")
                    predictions.append(velocity)
            prediction = predictions[0]
            if len(predictions) == 2:
                prediction = predictions[1] + np.float32(guidance) * (prediction - predictions[1])
            latents = latents + (sigmas[index + 1] - sigmas[index]) * prediction
            logger.info("Denoise %d/%d (t=%.3f)", index + 1, len(timesteps), float(timestep))
        packed_latents = latents.astype(np.float16)

        def decode_tile(value, key):
            edge = int(key.split(":")[0])
            return self._run("vae", image_size=(edge, edge), latents=value)["sample"]

        sample = tiled_decode(packed_latents, vae_settings, decode_tile, vae_tile_size)
        if not np.isfinite(sample).all():
            raise FloatingPointError("Nonfinite VAE output")
        pixels = np.rint(np.clip(sample[0].transpose(1, 2, 0) / 2 + 0.5, 0, 1) * 255).astype(np.uint8)
        image = Image.fromarray(pixels)
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image, latents
