"""Windows DPI awareness initialization.

Must be imported **before** ``mss`` and ``pyautogui`` so that Windows reports
physical pixel coordinates consistently across display scaling settings
(100%, 125%, 150%).
"""

from __future__ import annotations

import ctypes
import sys

from cua.platforms.base import DesktopAdapterError

_DPI_INITIALIZED = False
_E_ACCESSDENIED = -2147024891  # 0x80070005 as signed 32-bit HRESULT
_PROCESS_PER_MONITOR_DPI_AWARE = 2


def ensure_windows_dpi_awareness() -> None:
    """Enable Per-Monitor DPI awareness once, verifying the active mode."""
    global _DPI_INITIALIZED
    if _DPI_INITIALIZED:
        return

    windll = getattr(ctypes, "windll", None)
    if windll is None:
        if sys.platform != "win32":
            _DPI_INITIALIZED = True
            return
        raise DesktopAdapterError("ctypes.windll is unavailable on Windows.")

    try:
        shcore = windll.shcore
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        hr = shcore.SetProcessDpiAwareness(_PROCESS_PER_MONITOR_DPI_AWARE)
    except AttributeError as exc:
        raise DesktopAdapterError(
            "Per-Monitor DPI awareness API (shcore.SetProcessDpiAwareness) is unavailable."
        ) from exc
    except OSError as exc:
        raise DesktopAdapterError(f"Failed to call SetProcessDpiAwareness: {exc}") from exc

    if hr == 0:
        _DPI_INITIALIZED = True
        return

    if hr == _E_ACCESSDENIED:
        current_awareness = ctypes.c_int(0)
        shcore.GetProcessDpiAwareness.restype = ctypes.c_long
        get_hr = shcore.GetProcessDpiAwareness(0, ctypes.byref(current_awareness))
        if get_hr == 0 and current_awareness.value == _PROCESS_PER_MONITOR_DPI_AWARE:
            _DPI_INITIALIZED = True
            return
        raise DesktopAdapterError(
            f"Per-Monitor DPI awareness required (mode 2), but active mode is "
            f"{current_awareness.value} (get_hr={get_hr})."
        )

    raise DesktopAdapterError(
        f"SetProcessDpiAwareness(2) failed with HRESULT {hr}."
    )


ensure_windows_dpi_awareness()
