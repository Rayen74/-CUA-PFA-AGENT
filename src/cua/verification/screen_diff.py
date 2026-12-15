"""Screenshot comparison utilities using Pillow only (no numpy/OpenCV)."""

from __future__ import annotations

from PIL import Image, ImageChops


def change_ratio(before: Image.Image, after: Image.Image) -> float:
    """Return the fraction of differing pixels between ``before`` and ``after``.

    Returns ``1.0`` if the image dimensions differ.
    """
    if before.size != after.size:
        return 1.0

    width, height = before.size
    total_pixels = width * height
    if total_pixels == 0:
        return 0.0

    before_rgb = before if before.mode == "RGB" else before.convert("RGB")
    after_rgb = after if after.mode == "RGB" else after.convert("RGB")

    diff = ImageChops.difference(before_rgb, after_rgb).convert("L")
    unchanged_pixels = diff.histogram()[0]
    changed_pixels = total_pixels - unchanged_pixels
    return changed_pixels / total_pixels


def screen_changed(
    before: Image.Image,
    after: Image.Image,
    threshold: float = 0.001,
) -> bool:
    """Return ``True`` when ``change_ratio(before, after)`` exceeds ``threshold``."""
    return change_ratio(before, after) > threshold
