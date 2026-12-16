"""Unit tests for cua.perception.image_processor."""

from __future__ import annotations

import pytest
from PIL import Image

from cua.perception.image_processor import ImageProcessor, ProcessedImage


def test_converts_rgba_to_rgb_and_preserves_small_dimensions() -> None:
    img = Image.new("RGBA", (640, 480), color=(10, 20, 30, 128))
    processor = ImageProcessor(max_width=1280, max_height=720, mime_type="image/jpeg")
    result = processor.process(img)

    assert isinstance(result, ProcessedImage)
    assert result.original_size == (640, 480)
    assert result.processed_size == (640, 480)
    assert result.image_input.image.mode == "RGB"
    assert result.image_input.mime_type == "image/jpeg"


def test_resizes_large_image_preserving_aspect_ratio() -> None:
    img = Image.new("RGB", (1920, 1080), color=(0, 0, 0))
    processor = ImageProcessor(max_width=1280, max_height=720)
    result = processor.process(img)

    assert result.original_size == (1920, 1080)
    assert result.processed_size == (1280, 720)
    assert result.image_input.image.size == (1280, 720)


def test_resizes_portrait_image_preserving_aspect_ratio() -> None:
    img = Image.new("RGB", (1000, 2000), color=(0, 0, 0))
    processor = ImageProcessor(max_width=1000, max_height=1000)
    result = processor.process(img)

    assert result.original_size == (1000, 2000)
    assert result.processed_size == (500, 1000)


def test_invalid_bounds_raise_value_error() -> None:
    with pytest.raises(ValueError):
        ImageProcessor(max_width=0, max_height=720)
