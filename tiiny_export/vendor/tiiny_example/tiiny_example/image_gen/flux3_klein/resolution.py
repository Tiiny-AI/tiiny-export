"""Select output pixels from the FLUX full-frame VAE and split DiT profiles."""

RESOLUTION_PRESETS = {
    "512": {
        "1:1": (512, 512),
        "4:3": (640, 480),
        "3:4": (480, 640),
        "6:5": (768, 640),
        "5:6": (640, 768),
        "16:9": (736, 416),
        "9:16": (416, 736),
    },
    "1k": {
        "1:1": (1024, 1024),
        "4:3": (1280, 960),
        "3:4": (960, 1280),
        "16:9": (1536, 864),
        "9:16": (864, 1536),
        "8:5": (1536, 960),
        "5:8": (960, 1536),
    },
}


def decoder_profiles(config):
    profiles = {
        (bucket["width"], bucket["height"]): bucket["hmm_path"]
        for bucket in config.get("vae", {}).get("decoder_buckets", [])
    }
    profiles.update({tuple(map(int, size.split("x"))): path for size, path in config.get("decoders", {}).items()})
    return profiles


def resolve_image_size(config, width=None, height=None):
    if (width is None) != (height is None):
        raise ValueError("Provide width and height together, in output pixels")
    if width is None:
        width, height = config.get("width", 1024), config.get("height", 1024)
    if type(width) is not int or type(height) is not int or min(width, height) <= 0 or width % 16 or height % 16:
        raise ValueError("Output width and height must be positive integer pixel sizes divisible by 16")
    profiles = decoder_profiles(config)
    if config.get("vae", {}).get("tiling", False):
        supported = {(p["width"], p["height"]) for p in config["vae"]["output_sizes"]}
        if (width, height) not in supported:
            raise ValueError(f"Unsupported output size {width}x{height} for this tiled VAE package")
        if not profiles:
            raise ValueError("No ordinary VAE decoder tile in the package")
    elif (width, height) not in profiles:
        available = ", ".join(f"{w}x{h}" for w, h in sorted(profiles)) or "none"
        raise ValueError(f"No full-frame VAE for {width}x{height}; available WIDTHxHEIGHT: {available}")
    if config.get("abi_version") == 4:
        tokens = width * height // 256
        buckets = config["split_transformer"]["buckets"]
        for part in ("image", "output"):
            if part == "output" and config["split_transformer"].get("output_chunk_tokens"):
                continue
            if not any(bucket["tokens"] >= tokens for bucket in buckets[part]):
                raise ValueError(f"No split {part} profile covers {tokens} tokens for {width}x{height}")
        if not any(bucket["tokens"] >= tokens + 80 for bucket in buckets["joint"]):
            raise ValueError(f"No split joint profile covers image plus text for {width}x{height}")
    return width, height


def resolve_preset_size(config, resolution=None, aspect_ratio=None):
    if resolution is None and aspect_ratio is None and "width" in config and "height" in config:
        return resolve_image_size(config)
    resolution = (resolution or "1k").lower()
    aspect_ratio = aspect_ratio or "1:1"
    presets = RESOLUTION_PRESETS.get(resolution)
    if presets is None or aspect_ratio not in presets:
        available = ", ".join(presets) if presets else ", ".join(RESOLUTION_PRESETS)
        raise ValueError(
            f"Unsupported resolution/aspect ratio: {resolution}/{aspect_ratio}; "
            f"available {'aspect ratios' if presets else 'resolution tiers'}: {available}"
        )
    return resolve_image_size(config, *presets[aspect_ratio])
