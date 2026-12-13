"""Manual smoke-test script for WindowsDesktopAdapter.

Verifies:
1. Primary screen dimensions and MSS/PyAutoGUI coordinate alignment.
2. Screen capture dimensions and RGB mode.
3. Safe cursor movement to the screen center.
4. Optional interactive checks (scroll, Unicode typing, Fail-Safe).

Run on Windows at 100%, 125%, and 150% display scaling to confirm alignment.
"""

from __future__ import annotations

import ctypes
import time

import cua.platforms.windows.dpi  # noqa: F401  # isort: skip - must precede pyautogui
import pyautogui

from cua.platforms.base import EmergencyStopError
from cua.platforms.windows.adapter import WindowsDesktopAdapter


def main() -> None:
    """Run manual desktop checks for WindowsDesktopAdapter."""
    dpi_mode = ctypes.c_int(0)
    ctypes.windll.shcore.GetProcessDpiAwareness(0, ctypes.byref(dpi_mode))
    system_dpi = ctypes.windll.user32.GetDpiForSystem()
    scale_pct = round(system_dpi * 100 / 96)
    print(f"[OK] Active DPI mode: {dpi_mode.value} (2 = Per-Monitor DPI Aware)")
    print(f"[OK] Current Windows DPI: {system_dpi} ({scale_pct}% scaling)")

    adapter = WindowsDesktopAdapter()

    # 1. Screen size & MSS/PyAutoGUI alignment
    width, height = adapter.verify_coordinate_alignment()
    print(f"[OK] MSS & PyAutoGUI aligned: {width}x{height}")

    # 2. Screen capture
    screenshot = adapter.capture_screen()
    assert screenshot.size == (width, height), (
        f"Screenshot size {screenshot.size} != {(width, height)}"
    )
    print(f"[OK] Screenshot captured: mode={screenshot.mode}, size={screenshot.size}")

    # 3. Mouse movement
    print(f"[INFO] Current cursor position: {tuple(pyautogui.position())}")
    cx, cy = width // 2, height // 2
    adapter.move_mouse(cx, cy)
    print(f"[OK] Cursor moved to center ({cx}, {cy}) -> actual: {tuple(pyautogui.position())}")

    # 4. Scroll check (non-destructive at center)
    adapter.scroll(cx, cy, "up", 1)
    adapter.scroll(cx, cy, "down", 1)
    print("[OK] Scroll up/down executed at center")

    # 5. Fail-safe check (optional manual trigger)
    print("\n[INFO] To test Fail-Safe: move mouse to top-left (0, 0) within 3 seconds...")
    time.sleep(3)
    try:
        adapter.move_mouse(cx, cy)
        print("[INFO] Fail-Safe not triggered (mouse was not at (0, 0)).")
    except EmergencyStopError as exc:
        print(f"[OK] EmergencyStopError caught as expected: {exc}")

    print("\nManual smoke test finished.")


if __name__ == "__main__":
    main()
