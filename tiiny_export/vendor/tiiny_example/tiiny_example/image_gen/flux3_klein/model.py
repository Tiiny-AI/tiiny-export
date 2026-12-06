"""Run the FLUX.3 Klein ABI-v4 split pipeline on a Houmo device."""

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from tiiny_example.common.logging import get_logger
from tiiny_example.common.session import HmSession, install_weight_packages

from .denoiser import Denoiser
from .preprocessing import (
    decoder_latents,
    packed_image_tokens,
    prepare_text_inputs,
)
from .resolution import decoder_profiles, resolve_image_size


logger = get_logger(__name__)


class HMMSession(HmSession):
    def __init__(self, path, weight_manager):
        from tiiny_example.common.session import load_tcim

        tcim = load_tcim()

        self.path = path
        super().__init__(tcim.runtime.load(str(path), option=tcim.runtime.Option(weight_manager)))
        self._active_input_names = []
        self._active_input_info = []
        for index in range(self.get_num_inputs()):
            name = self.get_input_name(index)
            info = self.get_input_info(index)
            if name == "sdk_scratch":
                self.set_input(name, np.zeros(tuple(info.shape), dtype=np.dtype(info.dtype)))
            else:
                self._active_input_names.append(name)
                self._active_input_info.append(info)

    def run(self, inputs, output_name):
        requested = list(self.output_names) if output_name is None else [output_name]
        for name in requested:
            if name not in self.output_names:
                raise ValueError(f"{self.path.name}: unknown graph output {name}")
        for name, info in zip(self._active_input_names, self._active_input_info, strict=True):
            if name not in inputs:
                raise ValueError(f"{self.path.name}: missing graph input {name}")
            value = np.ascontiguousarray(inputs[name], dtype=info.dtype)
            if value.shape != tuple(info.shape):
                raise ValueError(f"{self.path.name}: {name} shape {value.shape}, expected {tuple(info.shape)}")
            self.set_input(name, value)
        self.model.run()
        self.sync()
        # The device can reuse its output buffer on the next call.
        outputs = {name: self.model.get_output(name).numpy().copy() for name in requested}
        return outputs if output_name is None else outputs[output_name]

    def close(self) -> None:
        for method in ("uninstall", "close"):
            fn = getattr(self.model, method, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass


class Flux3KleinModel:
    """An independently bucketed pipeline; one instance per worker."""

    def __init__(self, model_dir: str | Path, weight_manager=None) -> None:
        started = time.perf_counter()
        self.root = Path(model_dir).resolve()
        config_path = next(
            (
                self.root / name
                for name in ("config.json", "experiment.json", "test_config.json")
                if (self.root / name).is_file()
            ),
            None,
        )
        if config_path is None:
            raise FileNotFoundError(f"No FLUX model configuration in {self.root}")
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if self.config.get("abi_version") not in (4, 5) or "split_transformer" not in self.config:
            raise ValueError("FLUX.3 Klein requires an ABI-v4 or ABI-v5 split model package")
        if self.config.get("tiled_vae"):
            raise ValueError("Shared-GN VAE experiments are retired; use an ordinary tiled VAE package")
        self.decoder_profiles = decoder_profiles(self.config)
        text = self.config["text_encoder"]
        self.config["text_capacity"] = text["max_text_tokens"]
        self.config["steps"] = self.config.get("default_steps", 16)
        self.config["alpha"] = self.config.get("scheduler", {}).get("alpha", 6.93)
        components = {
            "text_encoder": {
                "hmm": self.config["text_encoder_hmm_path"],
                "output_name": "projected_text",
            },
            "vae_decoder": {"output_name": "sample"},
        }
        encoders = {
            f"{bucket['width']}x{bucket['height']}": bucket["hmm_path"]
            for bucket in self.config.get("vae", {}).get("encoder_buckets", [])
        }
        encoders.update(self.config.get("encoders", {}))
        for size, path in encoders.items():
            components[f"vae_encoder_{size}"] = {
                "hmm": path,
                "output_name": "latent_sample",
            }
        self.config["components"] = components
        self.sessions = {}
        self.weight_manager = weight_manager
        self._owns_weight_manager = weight_manager is None
        self._weights_installed = False
        self.tokenizer = None
        self.embedding = None
        self.last_decode_stats = None
        self.last_encode_stats = None
        self.active_denoiser = None
        logger.info("Loaded %s from %s in %.2fs", self.__class__.__name__, self.root, time.perf_counter() - started)

    def _session(self, component, path=None):
        path = self.root / (self.config["components"][component]["hmm"] if path is None else path)
        key = str(path.resolve())
        if key not in self.sessions:
            if not path.is_file():
                raise FileNotFoundError(f"Missing {component} HMM: {path}")
            owner = self.config.get("weight_owners", {}).get(path.name)
            if owner:
                self._session(component, path=owner)
            if self.weight_manager is None:
                from tiiny_example.common.session import load_tcim

                tcim = load_tcim()
                self.weight_manager = tcim.runtime.WeightManager(0)
            if not self._weights_installed:
                install_weight_packages(self.config, self.root, self.weight_manager)
                self._weights_installed = True
            self.sessions[key] = HMMSession(path, self.weight_manager)
        return self.sessions[key]

    def _release_sessions(self, *components: str) -> None:
        if not components:
            keys = list(self.sessions)
        else:
            prefixes = []
            for comp in components:
                comp_cfg = self.config["components"].get(comp, {})
                hmm_rel = comp_cfg.get("hmm")
                if hmm_rel:
                    prefixes.append(str((self.root / hmm_rel).resolve()))
            buckets = self.config.get("split_transformer", {}).get("buckets", {})
            for comp in components:
                for stream_buckets in buckets.values():
                    for b in stream_buckets:
                        if b.get("component") == comp:
                            prefixes.append(str((self.root / b["hmm_path"]).resolve()))
            keys = [k for k in self.sessions if k in prefixes]
        for key in keys:
            self.sessions.pop(key).close()

    def close(self) -> None:
        self._release_sessions()
        if self.weight_manager is not None and self._owns_weight_manager:
            fn = getattr(self.weight_manager, "close", None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
            self.weight_manager = None
            self._weights_installed = False

    def _run_split(self, component, bucket, inputs):
        outputs = self._session(component, path=bucket["hmm_path"]).run(inputs, None)
        return {name: torch.from_numpy(value) for name, value in outputs.items()}

    def _run(self, component, inputs, *, path=None):
        output_name = self.config["components"][component]["output_name"]
        return torch.from_numpy(self._session(component, path=path).run(inputs, output_name))

    def _reference_inputs(self, paths, capacity, resize):
        if bool(paths) != bool(capacity):
            mode = "reference images" if capacity else "text-to-image"
            raise ValueError(f"This model profile requires {mode}; select a matching --model-dir")
        if len(paths) > 10:
            raise ValueError("At most ten reference images are supported")

        encoders = {
            tuple(map(int, name.removeprefix("vae_encoder_").split("x"))): name
            for name in self.config["components"]
            if name.startswith("vae_encoder_")
        }
        prepared = []
        token_count = 0
        for path in paths:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
            plain_tiling = self.config.get("vae", {}).get("tiling", False)
            if plain_tiling and any(n % 16 for n in image.size):
                if not resize or min(image.size) < 16:
                    raise ValueError("Reference dimensions must be multiples of 16; use --resize-references")
                image = image.resize(tuple(n // 16 * 16 for n in image.size), Image.Resampling.LANCZOS)
            if not plain_tiling and image.size not in encoders:
                if not resize or len(encoders) != 1:
                    sizes = ", ".join(f"{width}x{height}" for width, height in encoders)
                    raise ValueError(f"{path}: unsupported reference size {image.size}; supported sizes: {sizes}")
                image = ImageOps.pad(
                    image,
                    next(iter(encoders)),
                    Image.Resampling.LANCZOS,
                    color=(127, 127, 127),
                )
            width, height = image.size
            token_count += width * height // 256
            if token_count > capacity:
                raise ValueError(f"References need {token_count} tokens; graph capacity is {capacity}")
            prepared.append((image, None if plain_tiling else encoders[image.size]))
        return prepared

    def _plain_vae(self, data, mode):
        from .tailed_vae import tiled_vae

        vae = self.config["vae"]
        profiles = vae[f"{mode}_buckets"]
        if not profiles:
            raise ValueError(f"No ordinary VAE {mode} tiles in the package")
        extent = max(data.shape[-2:]) * (16 if mode == "decoder" else 1)
        profiles = sorted(profiles, key=lambda profile: profile["width"])
        preferred = vae.get("preferred_tile_size")
        if preferred is not None:
            matches = [p for p in profiles if p["width"] == p["height"] == preferred]
            if not matches:
                raise ValueError(f"VAE tile {preferred} is unavailable for {mode}")
            profile = matches[0]
        else:
            profile = next((p for p in profiles if p["width"] >= extent), profiles[-1])
        size = profile["width"]
        if size != profile["height"]:
            raise ValueError("Ordinary tiled VAE requires square tile graphs")
        overlap = vae["tile_overlap_pixels"][f"{size}:{size}"]
        calls = 0
        started = time.perf_counter()

        def invoke(patch):
            nonlocal calls
            calls += 1
            return self._run(
                "vae_decoder" if mode == "decoder" else f"vae_encoder_{size}x{size}",
                {"latent_sample" if mode == "decoder" else "image": patch.half()},
                path=profile["hmm_path"],
            )

        result = tiled_vae(data, invoke, mode=mode, tile_size=size, overlap=overlap)
        stats = {
            "mode": "ordinary_tiled",
            "group_norm": "per_tile",
            "tile_size": size,
            "overlap": overlap,
            "tile_calls": calls,
            "seconds": time.perf_counter() - started,
        }
        if mode == "decoder":
            self.last_decode_stats = stats
        else:
            self.last_encode_stats = stats
        return result

    def _decode_latents(self, latent, *, width=None, height=None):
        if self.config.get("vae", {}).get("tiling", False):
            return self._plain_vae(latent, "decoder")
        if width is None:
            width, height = self.config["width"], self.config["height"]
        return self._run(
            "vae_decoder",
            {"latent_sample": latent},
            path=self.decoder_profiles[(width, height)],
        )

    @torch.inference_mode()
    def generate(
        self,
        prompt: str | None = None,
        *,
        reference_images: Sequence[str | Path] | None = None,
        resize_references: bool = False,
        seed: int = 42,
        initial_latents: torch.Tensor | np.ndarray | None = None,
        steps: int | None = None,
        alpha: float | None = None,
        width: int | None = None,
        height: int | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> tuple[Image.Image, torch.Tensor]:
        started = time.perf_counter()
        config = self.config
        width, height = resolve_image_size(config, width, height)
        self.last_decode_stats = None
        self.last_encode_stats = None
        prompt = config.get("prompt") if prompt is None else prompt
        if not prompt:
            raise ValueError("A prompt is required")
        steps = config["steps"] if steps is None else steps
        alpha = config["alpha"] if alpha is None else alpha
        if reference_images is None:
            reference_images = [self.root / record["image"] for record in config.get("references", [])]
        reference_capacity = config["image_condition"]["aggregate_reference_tokens"] if reference_images else 0
        images = self._reference_inputs(reference_images, reference_capacity, resize_references)

        shape = (1, width * height // 256, 128)
        if initial_latents is None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            initial_latents = torch.randn(shape, generator=generator, dtype=torch.float32)
        else:
            initial_latents = torch.as_tensor(initial_latents)
            if initial_latents.shape != shape or not torch.isfinite(initial_latents).all():
                raise ValueError(f"Initial latents must be finite and have shape {shape}")

        if self.tokenizer is None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(self.root / "tokenizer", local_files_only=True)
        if self.embedding is None:
            from safetensors.torch import load_file

            embedding_path = self.root / config["text_encoder"].get("token_embedding", "token_embedding.safetensors")
            self.embedding = load_file(str(embedding_path))["weight"]
        text_inputs, logical_length = prepare_text_inputs(
            self.tokenizer, prompt, self.embedding, config["text_capacity"]
        )
        text_session = self._session("text_encoder")
        if config["text_encoder"].get("uses_kv_cache") or text_session.has_input("key_cache"):
            text_inputs["active_tokens"] = torch.tensor([logical_length], dtype=torch.int32)
            for cache_name in ("key_cache", "value_cache"):
                if text_session.has_input(cache_name) and cache_name not in text_inputs:
                    text_inputs[cache_name] = np.zeros(
                        text_session.input_shape(cache_name),
                        dtype=text_session.input_dtype(cache_name),
                    )
        projected = torch.from_numpy(text_session.run(text_inputs, config["components"]["text_encoder"]["output_name"]))
        if projected.shape != (1, config["text_capacity"], 3072):
            raise ValueError("Text backend output must have shape [1, capacity, 3072]")
        projected = projected[:, :logical_length].cpu().half().contiguous()
        if not torch.isfinite(projected).all():
            raise FloatingPointError("Nonfinite text encoder output")
        if config["text_encoder"].get("uses_kv_cache"):
            self._release_sessions("text_encoder")
        references = []
        for image, encoder in images:
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float()[None] / 127.5 - 1
            encoded = (
                self._plain_vae(pixels.half(), "encoder")
                if config.get("vae", {}).get("tiling", False)
                else self._run(encoder, {"image": pixels.half()})
            )
            if not torch.isfinite(encoded).all():
                raise FloatingPointError("Nonfinite reference encoder output")
            references.append((packed_image_tokens(encoded), image.width, image.height))

        denoiser = Denoiser(
            config,
            self._run_split,
            projected,
            width=width,
            height=height,
            references=references,
        )
        self.active_denoiser = denoiser
        try:
            final = denoiser.denoise(initial_latents, steps=steps, alpha=alpha, progress=progress)
        finally:
            self.active_denoiser = None
            if denoiser.dynamic:
                self._release_sessions(
                    "transformer_image_stream",
                    "transformer_reference_stream",
                    "transformer_text_stream",
                    "transformer_joint",
                    "transformer_output",
                )
        decoded = self._decode_latents(
            decoder_latents(final, width=width, height=height),
            width=width,
            height=height,
        ).float()
        if decoded.shape != (1, 3, height, width):
            raise ValueError(f"Unexpected VAE output shape: {tuple(decoded.shape)}")
        if not torch.isfinite(decoded).all():
            raise FloatingPointError("Nonfinite VAE output")
        pixels = (decoded[0].clamp(-1, 1) + 1) * 127.5
        if config.get("image_rounding", "nearest") == "nearest":
            pixels = pixels.round()
        image = Image.fromarray(pixels.byte().permute(1, 2, 0).numpy())
        logger.info("Generated %dx%d image in %.2fs", image.width, image.height, time.perf_counter() - started)
        return image, final
