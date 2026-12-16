"""Detects the host OS and provides the corresponding platform adapter."""

from __future__ import annotations

import sys

from cua.platforms.base import DesktopAdapter


class UnsupportedPlatformError(RuntimeError):
    """Raised when no DesktopAdapter implementation exists for the host OS."""


def get_desktop_adapter(platform_name: str | None = None) -> DesktopAdapter:
    """Return a ``DesktopAdapter`` instance for ``platform_name`` (or ``sys.platform``)."""
    target = (platform_name if platform_name is not None else sys.platform).lower()

    if target.startswith("win"):
        from cua.platforms.windows.adapter import WindowsDesktopAdapter

        return WindowsDesktopAdapter()

    raise UnsupportedPlatformError(
        f"Unsupported platform {target!r}. Only Windows ('win32') is currently implemented."
    )
