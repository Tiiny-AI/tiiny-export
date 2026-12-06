"""Resolve output pixels and validate the package's VAE decode mode."""

RESOLUTION_PRESETS = {
    "512": {
        "1:1": (512, 512),
        "3:4": (480, 640),
        "4:3": (640, 480),
        "6:5": (768, 640),
        "5:6": (640, 768),
        "16:9": (736, 416),
        "9:16": (416, 736),
    },
    "1k": {
        "1:1": (1024, 1024),
        "3:4": (960, 1280),
        "4:3": (1280, 960),
        "16:9": (1536, 864),
        "9:16": (864, 1536),
        "8:5": (1536, 960),
        "5:8": (960, 1536),
    },
}


def resolve_preset_size(config, resolution="1k", aspect_ratio="1:1"):
    resolution = resolution.lower()
    presets = RESOLUTION_PRESETS.get(resolution)
    if presets is None:
        raise ValueError(f"Unsupported resolution tier {resolution}; available: {', '.join(RESOLUTION_PRESETS)}")
    if aspect_ratio not in presets:
        raise ValueError(
            f"Unsupported aspect ratio {aspect_ratio} for resolution tier {resolution}; available: {', '.join(presets)}"
        )
    return resolve_image_size(config, *presets[aspect_ratio])


def resolve_image_size(config, width=None, height=None):
    if (width is None) != (height is None):
        raise ValueError("Provide width and height together, both in output pixels")
    if width is None:
        width, height = config["width"], config["height"]
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0 or width % 16 or height % 16:
        raise ValueError("Output width and height must be positive integer pixel sizes divisible by 16")
    key = f"{width}:{height}"
    if key not in config["image_sizes"]:
        available = ", ".join(size.replace(":", "x") for size in config["image_sizes"])
        raise ValueError(f"Unsupported image size {width}x{height} pixels; available WIDTHxHEIGHT: {available}")
    settings = config.get("vae", {})
    if settings.get("mode") != "tiled":
        raise ValueError("MOSS Image runtime requires a tiled VAE package")
    tiles = settings.get("tile_sizes", [])
    if not tiles or settings.get("group_norm") != "per_tile":
        raise ValueError("Tiled VAE requires tile sizes and group_norm=per_tile")
    for tile in tiles:
        try:
            edge, other = (int(value) for value in tile.split(":"))
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid VAE tile size {tile}") from error
        if edge != other or edge <= 0 or edge % 64:
            raise ValueError(f"VAE tile must be a square multiple of 64 pixels: {tile}")
        if tile not in config["artifacts"]["vae"]:
            raise ValueError(f"No VAE tile artifact for {tile.replace(':', 'x')} pixels")
        overlap = settings.get("tile_overlap_pixels", {}).get(tile)
        if type(overlap) is not int or not 0 <= overlap < edge or overlap % 16:
            raise ValueError(f"Invalid overlap for VAE tile {tile}: expected a multiple of 16 pixels below {edge}")
    return width, height
