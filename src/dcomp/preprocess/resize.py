"""Stage 0 — preprocess: normalize mode, composite over white, bound size."""

from __future__ import annotations

from PIL import Image

from dcomp.preprocess.denoise import denoise_image


def composite_over_white(image: Image.Image) -> Image.Image:
    """Convert any mode to RGB, flattening transparency over white."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def resize_max_side(image: Image.Image, max_side: int) -> Image.Image:
    """Downscale with Lanczos only when the longest side exceeds max_side."""
    longest = max(image.size)
    if longest <= max_side:
        return image
    scale = max_side / longest
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def preprocess_image(
    image: Image.Image, *, max_side: int = 640, denoise: bool = False
) -> Image.Image:
    """Stage 0 entry point: RGB, opaque, longest side <= max_side."""
    rgb = composite_over_white(image)
    if denoise:
        rgb = denoise_image(rgb)
    return resize_max_side(rgb, max_side)
