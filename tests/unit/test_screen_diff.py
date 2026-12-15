"""Unit tests for cua.verification.screen_diff."""

from __future__ import annotations

from PIL import Image

from cua.verification.screen_diff import change_ratio, screen_changed


def test_identical_images_return_zero_ratio_and_false() -> None:
    img1 = Image.new("RGB", (10, 10), color=(255, 0, 0))
    img2 = Image.new("RGB", (10, 10), color=(255, 0, 0))
    assert change_ratio(img1, img2) == 0.0
    assert screen_changed(img1, img2) is False


def test_different_images_return_nonzero_ratio_and_true() -> None:
    img1 = Image.new("RGB", (10, 10), color=(0, 0, 0))
    img2 = Image.new("RGB", (10, 10), color=(0, 0, 0))
    img2.putpixel((0, 0), (255, 255, 255))
    ratio = change_ratio(img1, img2)
    assert ratio == 0.01
    assert screen_changed(img1, img2, threshold=0.001) is True


def test_completely_different_images_return_one() -> None:
    img1 = Image.new("RGB", (10, 10), color=(0, 0, 0))
    img2 = Image.new("RGB", (10, 10), color=(255, 255, 255))
    assert change_ratio(img1, img2) == 1.0
    assert screen_changed(img1, img2) is True


def test_different_sizes_return_one() -> None:
    img1 = Image.new("RGB", (10, 10), color=(0, 0, 0))
    img2 = Image.new("RGB", (20, 10), color=(0, 0, 0))
    assert change_ratio(img1, img2) == 1.0
    assert screen_changed(img1, img2) is True
