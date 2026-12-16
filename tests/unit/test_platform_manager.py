"""Unit tests for cua.platforms.platform_manager."""

from __future__ import annotations

import pytest

from cua.platforms.platform_manager import UnsupportedPlatformError, get_desktop_adapter
from cua.platforms.windows.adapter import WindowsDesktopAdapter


def test_get_desktop_adapter_returns_windows_adapter_on_win32() -> None:
    adapter = get_desktop_adapter("win32")
    assert isinstance(adapter, WindowsDesktopAdapter)


@pytest.mark.parametrize("platform_name", ["linux", "darwin", "freebsd"])
def test_get_desktop_adapter_raises_on_unsupported_platform(platform_name: str) -> None:
    with pytest.raises(UnsupportedPlatformError, match="Unsupported platform"):
        get_desktop_adapter(platform_name)
