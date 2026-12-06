"""Publish the actual graph ABI and manifest-selected artifact paths."""

from dataclasses import replace
from pathlib import Path

from tiiny_export.exporters.common.component_spec import ArtifactRegistry
from tiiny_export.exporters.common.craft.dynamic import (
    has_dynamic_tokens_port,
    load_graph_inputs,
    relpath_or_same,
    required_hmm,
)

from .specs import (
    IMAGE_CAPACITY,
    MODELS,
    REFERENCE_CAPACITY,
    REFERENCE_IMAGE_PIXELS,
    SPLIT_MODE_SLOTS,
    TEXT_LAYERS,
    declared_sizes,
    parse_size,
    token_count,
)


class Flux3ConfigBuilder:
    def __init__(self, model_type: str, *, output_dir: str | None = None):
        self.model_type = model_type
        self.config = MODELS[model_type]
        self.output_dir = output_dir

    def _path(self, path: str) -> str:
        return relpath_or_same(path, self.output_dir)

    def _hmm(self, registry: ArtifactRegistry, component: str, key="__default__") -> str:
        return required_hmm(registry, component, key, self.output_dir)

    def build(self, *, artifact_registry: ArtifactRegistry, model_name: str) -> dict:
        cfg = self.config
        root = Path(self.output_dir or ".")

        names = (
            "transformer_image_stream",
            "transformer_reference_stream",
            "transformer_text_stream",
            "transformer_joint",
            "transformer_output",
        )
        recorded = [tuple(sorted(artifact_registry.get_hmm_map(name))) for name in names]
        dynamic = [
            any(has_dynamic_tokens_port(artifact_registry, name, key, root) for key in keys)
            for name, keys in zip(names, recorded, strict=True)
        ]
        if any(dynamic) and not all(dynamic):
            raise RuntimeError("Mixed fixed/dynamic Flux3 DiT components; re-export all five transformer stages")
        if all(dynamic):
            if any(
                not all(has_dynamic_tokens_port(artifact_registry, name, key, root) for key in keys)
                for name, keys in zip(names, recorded, strict=True)
            ):
                raise RuntimeError("Mixed fixed/dynamic Flux3 DiT buckets; re-export the transformer group")
            image, reference, text, joint, output = recorded
            sizes = declared_sizes(cfg, image[-1])
            cfg = replace(
                cfg,
                image_stream_tokens=image,
                reference_stream_tokens=reference,
                text_stream_tokens=text,
                joint_tokens=joint,
                output_tokens=output,
                reference_tokens=reference[-1],
                image_sizes=sizes,
                experimental_image_sizes=tuple(size for size in sizes if size != "1024:1024"),
            )
        text_dynamic = has_dynamic_tokens_port(artifact_registry, "text_encoder", "__default__", root)
        if text_dynamic:
            ports = load_graph_inputs(artifact_registry, "text_encoder", "__default__", root) or {}
            key, value = ports.get("key_cache"), ports.get("value_cache")
            if (
                key is None
                or value is None
                or key.get("dtype") != "float16"
                or value.get("dtype") != "float16"
                or key.get("shape") != value.get("shape")
                or len(key.get("shape", [])) != 4
                or key["shape"][0] != 1
                or key["shape"][2] != cfg.text_tokens
            ):
                raise RuntimeError("Dynamic Flux3 text encoder requires matching FP16 KV cache ports")
        transformer_buckets = []
        for mode, reference_tokens in (("text_to_image", 0), ("image_edit", cfg.reference_tokens)):
            for size in cfg.image_sizes:
                width, height = parse_size(size)
                capacity = next(n for n in cfg.image_stream_tokens if n >= token_count(size))
                transformer_buckets.append(
                    dict(
                        mode=mode,
                        width=width,
                        height=height,
                        image_tokens=capacity,
                        valid_image_tokens=token_count(size),
                        experimental=size in cfg.experimental_image_sizes,
                        text_tokens=cfg.text_tokens,
                        reference_tokens=reference_tokens,
                        image_stream_hmm_path=self._hmm(artifact_registry, "transformer_image_stream", capacity),
                        output_hmm_path=self._hmm(artifact_registry, "transformer_output", capacity),
                    )
                )
        vae = dict(
            decoder_buckets=[
                dict(
                    width=parse_size(size)[0],
                    height=parse_size(size)[1],
                    hmm_path=self._hmm(artifact_registry, "vae_decoder", size),
                )
                for size in cfg.decoder_sizes
            ],
            encoder_buckets=[
                dict(
                    width=parse_size(size)[0],
                    height=parse_size(size)[1],
                    hmm_path=self._hmm(artifact_registry, "vae_encoder", size),
                )
                for size in cfg.encoder_sizes
            ],
        )
        vae.update(
            dict(
                scale_factor=8,
                patch_size=[2, 2],
                packed_scale_factor=16,
                latent_channels=32,
                packed_latent_channels=128,
                latent_layout="BCHW",
                input_range=[-1, 1],
                normalization="batch_norm_in_graph",
                encoder_uses_mean=True,
                tiling=True,
                group_norm="per_tile",
                tile_overlap_pixels={size: parse_size(size)[0] // 4 for size in cfg.decoder_sizes},
                output_sizes=[dict(width=parse_size(size)[0], height=parse_size(size)[1]) for size in cfg.image_sizes],
            )
        )
        config = dict(
            model_type=self.model_type,
            abi_version=4,
            graph_io_dtype="float16",
            model_name=model_name,
            default_steps=16,
            default_guidance_scale=None,
            text_encoder_hmm_path=self._hmm(artifact_registry, "text_encoder"),
            weight_manifests={
                name: self._path(package["index"]) for name, package in artifact_registry.get_weight_packages().items()
            },
            text_encoder=dict(
                token_embedding="token_embedding.safetensors",
                tokenizer_path="tokenizer",
                hidden_size=2560,
                output_layers=list(TEXT_LAYERS),
                source_feature_dim=20480,
                output_dim=3072,
                max_text_tokens=cfg.text_tokens,
                input_sequence_length=cfg.text_tokens,
                pad_multiple=80,
                output="scaled_projected_text",
                projection_residual_scale=cfg.residual_scale,
                uses_vision=False,
                uses_kv_cache=False,
                rope_theta=5000000,
                head_dim=128,
                padding_position_id=1,
                padding_side="right",
            ),
            transformer_buckets=transformer_buckets,
            transformer=dict(
                residual_scale=cfg.residual_scale,
                projected_text_is_scaled=True,
                attention="bidirectional",
                persistent_condition_cache=False,
                token_order=["image", "reference", "text"],
                hidden_size=3072,
                num_heads=24,
                head_dim=128,
                early_layers=5,
                joint_layers=28,
                timestep_frequency_rows=["current", "zero", "target"],
                timestep_embedding=dict(embedding_dim=256, scale=1000, max_period=10000, cosine_first=True),
                rope=dict(
                    axes_dim=[32, 32, 32, 32],
                    theta=10000,
                    layout="half_rotate",
                    tensor_dim=128,
                    axes=["time", "height", "width", "sequence"],
                    image_spatial_scale=0.5,
                    reference_sequence_id="-(index+1)",
                    implementation="runtime_cos_sin",
                    text_positions="0_to_logical_length_minus_1",
                    inputs=dict(
                        dtype="float16",
                        layout="BTHD",
                        image=["rope_cos", "rope_sin"],
                        text=["rope_cos", "rope_sin"],
                        reference=["rope_cos", "rope_sin"],
                        joint=["rope_cos", "rope_sin"],
                        batch=1,
                        broadcast_heads=1,
                        channels=128,
                    ),
                ),
                attention_mask=dict(format="additive", visible=0, masked=-65504, layout="B11K"),
            ),
            scheduler=dict(type="flux3_flow_map", alpha=6.93, guidance=None, state_dtype="float32"),
            image_condition=dict(
                max_reference_images=10,
                aggregate_reference_tokens=cfg.reference_tokens,
                max_total_pixels=cfg.reference_tokens * 256,
            ),
            prompt_upsampler=dict(required=True, included=False, accepts_full_scene_caption=True),
            vae=vae,
            runtime=dict(source_config="source_model_config.json"),
        )
        config["transformer"]["execution"] = "split"
        config["split_transformer"] = dict(
            token_order=["image", "reference", "text"],
            mode_slots=SPLIT_MODE_SLOTS,
            modality_indices=dict(image=0, reference=1, text=2),
            packing="valid_stream_rows_then_joint_tail_padding",
            stream_outputs=["hidden_states", "shift", "scale", "gate", "time_vector"],
            modulation_layout="B_mode_slots_hidden",
            selector_layout="B_tokens_mode_slots",
            buckets={
                "image": [
                    dict(
                        tokens=capacity,
                        component="transformer_image_stream",
                        hmm_path=self._hmm(artifact_registry, "transformer_image_stream", capacity),
                    )
                    for capacity in cfg.image_stream_tokens
                ],
                "reference": [
                    dict(
                        tokens=capacity,
                        component="transformer_reference_stream",
                        hmm_path=self._hmm(artifact_registry, "transformer_reference_stream", capacity),
                    )
                    for capacity in cfg.reference_stream_tokens
                ],
                "text": [
                    dict(
                        tokens=capacity,
                        component="transformer_text_stream",
                        hmm_path=self._hmm(artifact_registry, "transformer_text_stream", capacity),
                    )
                    for capacity in cfg.text_stream_tokens
                ],
                "joint": [
                    dict(
                        tokens=capacity,
                        component="transformer_joint",
                        hmm_path=self._hmm(artifact_registry, "transformer_joint", capacity),
                    )
                    for capacity in cfg.joint_tokens
                ],
                "output": [
                    dict(
                        tokens=capacity,
                        component="transformer_output",
                        hmm_path=self._hmm(artifact_registry, "transformer_output", capacity),
                    )
                    for capacity in cfg.output_tokens
                ],
            },
        )
        config["runtime"]["split_denoiser"] = "SplitDenoiser"
        if all(dynamic):
            config["abi_version"] = 5
            config["split_transformer"]["execution"] = "dynamic_prefix_v1"
            # Capacities are read from registered graphs; older dynamic packages retain their budgets.
            config["transformer"]["max_output_pixels"] = cfg.image_stream_tokens[-1] * 256
            if cfg.image_stream_tokens[-1] >= IMAGE_CAPACITY:
                config["transformer"]["max_output_side"] = max(max(parse_size(size)) for size in cfg.image_sizes)
            if cfg.reference_stream_tokens[-1] >= REFERENCE_CAPACITY:
                config["image_condition"]["per_image_max_pixels"] = REFERENCE_IMAGE_PIXELS
            config["vae"]["runtime_tiling"] = "overlap_blend_v1"
        if text_dynamic:
            config["abi_version"] = 5
            config["text_encoder"]["uses_kv_cache"] = True
            config["text_encoder"]["execution"] = "masked_chunked_prefill_v1"
        return config
