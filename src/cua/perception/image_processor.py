"""Preprocesses screenshots for VLM consumption and coordinate mapping."""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from cua.providers.base import ImageInput


@dataclass(frozen=True)
class ProcessedImage:
    """Result of preprocessing a screenshot for VLM inference."""

    image_input: ImageInput
    original_size: tuple[int, int]
    processed_size: tuple[int, int]


class ImageProcessor:
    """Converts and resizes Pillow screenshots while preserving aspect ratio."""

    def __init__(
        self,
        max_width: int = 1280,
        max_height: int = 720,
        mime_type: str = "image/png",
    ) -> None:
        if max_width <= 0 or max_height <= 0:
            raise ValueError("max_width and max_height must be positive integers.")
        self._max_width = max_width
        self._max_height = max_height
        self._mime_type = mime_type

    def process(self, screenshot: Image.Image) -> ProcessedImage:
        """Convert ``screenshot`` to RGB and resize within configured bounds."""
        if not isinstance(screenshot, Image.Image):
            raise TypeError("screenshot must be a PIL.Image.Image.")

        original_size = screenshot.size
        width, height = original_size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid screenshot dimensions: {original_size}.")

        rgb_image = screenshot if screenshot.mode == "RGB" else screenshot.convert("RGB")
        scale = min(self._max_width / width, self._max_height / height, 1.0)
        if scale < 1.0:
            new_width = max(1, round(width * scale))
            new_height = max(1, round(height * scale))
            rgb_image = rgb_image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        return ProcessedImage(
            image_input=ImageInput(image=rgb_image, mime_type=self._mime_type),
            original_size=original_size,
            processed_size=rgb_image.size,
        )
