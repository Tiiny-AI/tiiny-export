from __future__ import annotations

from dataclasses import dataclass

from tiiny_export.exporters.common.component_spec import ComponentSpec


@dataclass(frozen=True)
class SenseNovaExportConfig:
    model_dir: str
    text_sequence_length: int
    max_decode_tokens: int
    max_text_tokens: int
    prefix_cache_tokens: int
    max_image_tokens: int
    image_token_buckets: tuple[int, ...]
    patch_size: int
    merge_size: int
    hidden_size: int
    head_dim: int
    num_layers: int
    num_kv_heads: int
    resolutions: tuple[tuple[int, int], ...]
    image_llm_buckets: tuple[int, ...] = ()
    reference_image_token_capacity: int = 10 * 1024
    max_reference_images: int = 10
    reference_max_pixels: int = 1024 * 1024
    use_pixel_head: bool = False
    default_steps: int = 50
    default_guidance_scale: float = 4.0
    noise_scale_max_value: float = 8.0

    @property
    def max_text_sequence_length(self) -> int:
        return self.max_text_tokens

    @property
    def prefix_cache_length(self) -> int:
        return self.prefix_cache_tokens

    @property
    def cache_capacity(self) -> int:
        return self.prefix_cache_length

    @property
    def max_graph_context_length(self) -> int:
        return self.cache_capacity + self.max_image_tokens


RESOLUTIONS = (
    (512, 512),
    (480, 640), (640, 480),
    (768, 480), (640, 480),
    (736, 416), (416, 736),
    (1024, 1024),
    (960, 1280), (1280, 960),
    (1536, 864), (864, 1536),
    (1536, 960), (960, 1536),
    (2048, 2048),
    (2400, 1792), (1792, 2400),
    (2560, 1600), (1600, 2560),
    (2752, 1536), (1536, 2752),
)


MODELS: dict[str, SenseNovaExportConfig] = {
    "sensenova_u1_8b_mot_infographic": SenseNovaExportConfig(
        model_dir="SenseTime/SenseNova-U1-8B-MoT-Infographic",
        text_sequence_length=256,
        max_decode_tokens=4096,
        max_text_tokens=8192,
        prefix_cache_tokens=12288,
        max_image_tokens=4224,
        image_token_buckets=(4224,),
        patch_size=16,
        merge_size=2,
        hidden_size=4096,
        head_dim=128,
        num_layers=42,
        num_kv_heads=8,
        resolutions=RESOLUTIONS,
        use_pixel_head=False,
        noise_scale_max_value=8.0,
    ),
    "sensenova_u1_5_8b_mot_sft": SenseNovaExportConfig(
        model_dir="SenseTime/SenseNova-U1.5-8B-MoT-SFT",
        text_sequence_length=256,
        max_decode_tokens=4096,
        max_text_tokens=8192,
        prefix_cache_tokens=12288,
        max_image_tokens=4224,
        # Keep compact low/mid-resolution cores while using a 4224-token
        # core for the high-resolution buckets supported by the native model.
        # The pixel head remains dynamic and handles the exact 2-D grid after
        # the runtime aligns dimensions to 32 pixels.
        image_token_buckets=(576, 1536, 4224),
        image_llm_buckets=(576, 1536, 4224),
        patch_size=16,
        merge_size=2,
        hidden_size=4096,
        head_dim=128,
        num_layers=42,
        num_kv_heads=8,
        resolutions=RESOLUTIONS,
        use_pixel_head=True,
        noise_scale_max_value=16.0,
    ),
}


def image_token_count(cfg: SenseNovaExportConfig, width: int, height: int) -> int:
    effective_patch = cfg.patch_size * cfg.merge_size
    if cfg.use_pixel_head:
        width, height = aligned_image_size(cfg, width, height)
    elif width % effective_patch or height % effective_patch:
        raise ValueError(f"SenseNova resolution must be divisible by {effective_patch}: {width}x{height}")
    return (width // effective_patch) * (height // effective_patch)


def aligned_image_size(cfg: SenseNovaExportConfig, width: int, height: int) -> tuple[int, int]:
    """Return the internal generation size aligned to the merged patch grid."""
    effective_patch = cfg.patch_size * cfg.merge_size
    if width <= 0 or height <= 0:
        raise ValueError(f"SenseNova resolution must be positive: {width}x{height}")
    aligned_width = ((width + effective_patch - 1) // effective_patch) * effective_patch
    aligned_height = ((height + effective_patch - 1) // effective_patch) * effective_patch
    return aligned_width, aligned_height


def aligned_image_token_count(cfg: SenseNovaExportConfig, width: int, height: int) -> int:
    aligned_width, aligned_height = aligned_image_size(cfg, width, height)
    effective_patch = cfg.patch_size * cfg.merge_size
    return (aligned_width // effective_patch) * (aligned_height // effective_patch)


def build_image_embedder_spec(*, vision_branch: str = "generation", name: str = "image_embedder") -> ComponentSpec:
    from . import sensenova_image_embedder_cpu_export as _m

    return ComponentSpec(
        name=name,
        kind="cpu_onnx",
        export_fn=_m.export_component,
        params={"vision_branch": vision_branch},
    )


def build_pixel_head_spec(cfg: SenseNovaExportConfig, *, int8: bool) -> ComponentSpec:
    from . import sensenova_pixel_head_cpu_export as _m

    del int8
    effective_patch = cfg.patch_size * cfg.merge_size
    grid_heights = [
        aligned_image_size(cfg, width, height)[1] // effective_patch for width, height in cfg.resolutions
    ]
    grid_widths = [aligned_image_size(cfg, width, height)[0] // effective_patch for width, height in cfg.resolutions]
    return ComponentSpec(
        name="pixel_head",
        kind="cpu_onnx",
        export_fn=_m.export_dynamic_component,
        params={
            "hidden_size": cfg.hidden_size,
            "output_patch_size": effective_patch,
            "example_grid": (16, 16),
            "min_grid": (min(grid_heights), min(grid_widths)),
            "max_grid": (max(grid_heights), max(grid_widths)),
            "dtype": "float16",
        },
    )
