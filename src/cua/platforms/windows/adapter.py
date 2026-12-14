"""Windows-specific implementation of the DesktopAdapter interface.

Uses ``mss`` for fast screen capture, ``Pillow`` for image conversion, and
``PyAutoGUI`` / Win32 ``SendInput`` for simulated mouse and keyboard input.

DPI & Coordinate Alignment:
    On Windows, ``mss`` and ``PyAutoGUI`` can disagree on coordinates when
    display scaling (e.g. 125% or 150%) is enabled unless the Python process is
    marked DPI-aware **before** those libraries are imported.
    ``_ensure_windows_dpi_awareness()`` runs once at module import time, checks
    Win32 return codes, and handles already-configured DPI awareness cleanly.

Windows-specific limitations:
- Captures and interacts with the **primary monitor** (``mss.monitors[1]``).
  Multi-monitor setups with negative coordinates or secondary displays are not
  targeted in this foundational implementation.
- Elevated (Administrator) windows cannot be controlled by a non-elevated
  Python process due to Windows UIPI (User Interface Privilege Isolation).
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes

import cua.platforms.windows.dpi  # noqa: F401  # isort: skip - must precede mss and pyautogui
import mss
import pyautogui
from PIL import Image

from cua.platforms.base import (
    DesktopAdapter,
    DesktopAdapterError,
    EmergencyStopError,
    ScreenSize,
    ScrollDirection,
)

_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_WHEEL_DELTA = 120  # Windows standard wheel notch unit (120 units = 1 detent)
_TYPE_CHUNK_SIZE = 16


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


# Preserve PyAutoGUI's emergency fail-safe (moving mouse to top-left corner
# aborts the operation by raising pyautogui.FailSafeException).
pyautogui.FAILSAFE = True


def _send_unicode_text(text: str) -> None:
    """Send Unicode text via Win32 SendInput (KEYEVENTF_UNICODE)."""
    utf16_bytes = text.encode("utf-16-le")
    code_units = [
        int.from_bytes(utf16_bytes[i : i + 2], "little")
        for i in range(0, len(utf16_bytes), 2)
    ]

    inputs = (_INPUT * (len(code_units) * 2))()
    for idx, unit in enumerate(code_units):
        down = inputs[idx * 2]
        down.type = _INPUT_KEYBOARD
        down.union.ki = _KEYBDINPUT(
            wVk=0,
            wScan=unit,
            dwFlags=_KEYEVENTF_UNICODE,
            time=0,
            dwExtraInfo=0,
        )

        up = inputs[idx * 2 + 1]
        up.type = _INPUT_KEYBOARD
        up.union.ki = _KEYBDINPUT(
            wVk=0,
            wScan=unit,
            dwFlags=_KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP,
            time=0,
            dwExtraInfo=0,
        )

    sent = ctypes.windll.user32.SendInput(
        len(inputs),
        ctypes.byref(inputs),
        ctypes.sizeof(_INPUT),
    )
    if sent != len(inputs):
        raise DesktopAdapterError(
            f"SendInput sent {sent}/{len(inputs)} keyboard events."
        )


class WindowsDesktopAdapter(DesktopAdapter):
    """Windows desktop interaction adapter built on mss, Pillow, and PyAutoGUI."""

    def capture_screen(self) -> Image.Image:
        """Capture the primary Windows monitor and return an RGB PIL Image."""
        try:
            with mss.mss() as sct:
                monitor = sct.monitors[1]
                sct_img = sct.grab(monitor)
                return Image.frombytes(
                    "RGB",
                    sct_img.size,
                    sct_img.bgra,
                    "raw",
                    "BGRX",
                )
        except Exception as exc:
            raise DesktopAdapterError(f"Failed to capture screen: {exc}") from exc

    def get_screen_size(self) -> ScreenSize:
        """Return the primary Windows monitor dimensions as ``(width, height)``."""
        try:
            with mss.mss() as sct:
                monitor = sct.monitors[1]
                return int(monitor["width"]), int(monitor["height"])
        except Exception as exc:
            raise DesktopAdapterError(f"Failed to get screen size: {exc}") from exc

    def verify_coordinate_alignment(self) -> ScreenSize:
        """Verify that MSS and PyAutoGUI report identical primary screen dimensions."""
        mss_size = self.get_screen_size()
        try:
            pg_raw = pyautogui.size()
            pg_size: ScreenSize = (int(pg_raw[0]), int(pg_raw[1]))
        except Exception as exc:
            raise DesktopAdapterError(f"Failed to query PyAutoGUI screen size: {exc}") from exc

        if mss_size != pg_size:
            raise DesktopAdapterError(
                f"Coordinate mismatch: MSS reports {mss_size}, PyAutoGUI reports {pg_size}."
            )
        return mss_size

    def _validate_coordinates(self, x: int, y: int) -> None:
        """Ensure ``(x, y)`` are integers within the primary screen bounds."""
        if (
            not isinstance(x, int)
            or not isinstance(y, int)
            or isinstance(x, bool)
            or isinstance(y, bool)
        ):
            raise ValueError(f"Coordinates must be integers, got ({x!r}, {y!r}).")  # noqa: TRY004
        if (x, y) == (0, 0):
            raise ValueError("Coordinates (0, 0) are reserved for the emergency fail-safe stop.")
        width, height = self.get_screen_size()
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError(
                f"Coordinates ({x}, {y}) out of bounds (0..{width - 1}, 0..{height - 1})."
            )

    def click(self, x: int, y: int) -> None:
        """Perform a left mouse click at ``(x, y)``."""
        self._validate_coordinates(x, y)
        try:
            pyautogui.click(x=x, y=y)
        except pyautogui.FailSafeException as exc:
            raise EmergencyStopError("Emergency fail-safe triggered during click.") from exc
        except Exception as exc:
            raise DesktopAdapterError(f"Click at ({x}, {y}) failed: {exc}") from exc

    def double_click(self, x: int, y: int) -> None:
        """Perform a left mouse double-click at ``(x, y)``."""
        self._validate_coordinates(x, y)
        try:
            pyautogui.doubleClick(x=x, y=y)
        except pyautogui.FailSafeException as exc:
            raise EmergencyStopError("Emergency fail-safe triggered during double_click.") from exc
        except Exception as exc:
            raise DesktopAdapterError(f"Double-click at ({x}, {y}) failed: {exc}") from exc

    def right_click(self, x: int, y: int) -> None:
        """Perform a right mouse click at ``(x, y)``."""
        self._validate_coordinates(x, y)
        try:
            pyautogui.rightClick(x=x, y=y)
        except pyautogui.FailSafeException as exc:
            raise EmergencyStopError("Emergency fail-safe triggered during right_click.") from exc
        except Exception as exc:
            raise DesktopAdapterError(f"Right-click at ({x}, {y}) failed: {exc}") from exc

    def drag_and_drop(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """Drag with the left mouse button from ``(x1, y1)`` to ``(x2, y2)``."""
        self._validate_coordinates(x1, y1)
        self._validate_coordinates(x2, y2)
        mouse_down = False
        try:
            pyautogui.moveTo(x=x1, y=y1)
            pyautogui.mouseDown(x=x1, y=y1, button="left")
            mouse_down = True
            pyautogui.moveTo(x=x2, y=y2, duration=0.5)
        except pyautogui.FailSafeException as exc:
            raise EmergencyStopError(
                "Emergency fail-safe triggered during drag_and_drop."
            ) from exc
        except Exception as exc:
            raise DesktopAdapterError(
                f"Drag and drop from ({x1}, {y1}) to ({x2}, {y2}) failed: {exc}"
            ) from exc
        finally:
            if mouse_down:
                prev_failsafe = pyautogui.FAILSAFE
                pyautogui.FAILSAFE = False
                try:
                    pyautogui.mouseUp(button="left")
                finally:
                    pyautogui.FAILSAFE = prev_failsafe

    def move_mouse(self, x: int, y: int) -> None:
        """Move the mouse cursor to ``(x, y)``."""
        self._validate_coordinates(x, y)
        try:
            pyautogui.moveTo(x=x, y=y)
        except pyautogui.FailSafeException as exc:
            raise EmergencyStopError("Emergency fail-safe triggered during move_mouse.") from exc
        except Exception as exc:
            raise DesktopAdapterError(f"Move mouse to ({x}, {y}) failed: {exc}") from exc

    def type_text(self, text: str) -> None:
        """Type ``text`` (including Unicode) in small chunks with fail-safe checks.

        Converts ``\\n`` to Enter and ``\\t`` to Tab, and never splits UTF-16
        surrogate pairs across chunks.
        """
        if not isinstance(text, str) or not text:
            raise ValueError("Text to type must be a non-empty string.")
        try:
            normalized = text.replace("\r\n", "\n")
            buf: list[str] = []

            def _flush_buffer() -> None:
                if not buf:
                    return
                segment = "".join(buf)
                buf.clear()
                for i in range(0, len(segment), _TYPE_CHUNK_SIZE):
                    pyautogui.failSafeCheck()
                    _send_unicode_text(segment[i : i + _TYPE_CHUNK_SIZE])

            for ch in normalized:
                if ch == "\n":
                    _flush_buffer()
                    pyautogui.failSafeCheck()
                    pyautogui.press("enter")
                elif ch == "\t":
                    _flush_buffer()
                    pyautogui.failSafeCheck()
                    pyautogui.press("tab")
                else:
                    buf.append(ch)
            _flush_buffer()
        except pyautogui.FailSafeException as exc:
            raise EmergencyStopError("Emergency fail-safe triggered during type_text.") from exc
        except DesktopAdapterError:
            raise
        except Exception as exc:
            raise DesktopAdapterError(f"Typing text failed: {exc}") from exc

    def press_key(self, key: str) -> None:
        """Press and release a single keyboard key."""
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Key name must be a non-empty string.")
        if key not in pyautogui.KEYBOARD_KEYS:
            raise ValueError(f"Unknown key {key!r}; not in pyautogui.KEYBOARD_KEYS.")
        try:
            pyautogui.press(key)
        except pyautogui.FailSafeException as exc:
            raise EmergencyStopError("Emergency fail-safe triggered during press_key.") from exc
        except Exception as exc:
            raise DesktopAdapterError(f"Pressing key {key!r} failed: {exc}") from exc

    def hotkey(self, *keys: str) -> None:
        """Execute a keyboard shortcut by pressing ``keys`` together."""
        if not keys or any(not isinstance(k, str) or not k.strip() for k in keys):
            raise ValueError("Hotkey requires at least one non-empty key name.")
        invalid = [k for k in keys if k not in pyautogui.KEYBOARD_KEYS]
        if invalid:
            raise ValueError(f"Unknown hotkey key(s) {invalid!r}; not in pyautogui.KEYBOARD_KEYS.")
        try:
            pyautogui.hotkey(*keys)
        except pyautogui.FailSafeException as exc:
            raise EmergencyStopError("Emergency fail-safe triggered during hotkey.") from exc
        except Exception as exc:
            raise DesktopAdapterError(f"Hotkey {keys!r} failed: {exc}") from exc

    def scroll(self, x: int, y: int, direction: ScrollDirection, amount: int) -> None:
        """Scroll vertically ``"up"`` or ``"down"`` at ``(x, y)``.

        Args:
            x: Horizontal pixel coordinate.
            y: Vertical pixel coordinate.
            direction: ``"up"`` or ``"down"``.
            amount: Positive number of wheel notches (1 notch = ``120`` Windows
                ``WHEEL_DELTA`` units).
        """
        self._validate_coordinates(x, y)
        if direction not in ("up", "down"):
            raise ValueError(f"Invalid scroll direction {direction!r}; expected 'up' or 'down'.")
        if not isinstance(amount, int) or isinstance(amount, bool) or amount <= 0:
            raise ValueError(f"Scroll amount must be a positive integer, got {amount!r}.")
        delta = amount * _WHEEL_DELTA
        clicks = delta if direction == "up" else -delta
        try:
            pyautogui.scroll(clicks, x=x, y=y)
        except pyautogui.FailSafeException as exc:
            raise EmergencyStopError("Emergency fail-safe triggered during scroll.") from exc
        except Exception as exc:
            raise DesktopAdapterError(f"Scroll {direction} at ({x}, {y}) failed: {exc}") from exc
