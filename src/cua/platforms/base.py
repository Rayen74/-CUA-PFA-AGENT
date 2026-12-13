"""Abstract base interface for OS-specific desktop interaction adapters.

Defines the OS-independent ``DesktopAdapter`` contract and shared types
(``ScreenSize``, ``ScrollDirection``) used by all platform-specific
implementations (Windows, Linux, macOS).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from PIL import Image

ScreenSize = tuple[int, int]
"""Screen dimensions as ``(width, height)`` in pixels."""

ScrollDirection = Literal["up", "down"]
"""Supported vertical scroll directions."""


class DesktopAdapterError(RuntimeError):
    """Raised when a desktop interaction or screen capture operation fails."""


class EmergencyStopError(Exception):
    """Raised when the user triggers the emergency fail-safe stop.

    Intentionally does NOT inherit from ``DesktopAdapterError`` so that
    recoverable error handlers catching ``DesktopAdapterError`` never swallow
    an emergency stop.
    """


class DesktopAdapter(ABC):
    """OS-independent contract for screenshot-based desktop interaction.

    All platform adapters (e.g. Windows, Linux, macOS) must inherit from this
    class and implement every abstract method using simulated human mouse and
    keyboard input plus screen capture—without relying on accessibility trees,
    DOM inspection, or direct filesystem/shell manipulation.
    """

    @abstractmethod
    def capture_screen(self) -> Image.Image:
        """Capture the current primary screen and return it as a PIL Image.

        Returns:
            A ``PIL.Image.Image`` in RGB mode representing the current screen.

        Raises:
            DesktopAdapterError: If screen capture fails.
        """

    @abstractmethod
    def get_screen_size(self) -> ScreenSize:
        """Return the primary screen dimensions in pixels.

        Returns:
            A ``(width, height)`` tuple of positive integers.

        Raises:
            DesktopAdapterError: If screen dimensions cannot be determined.
        """

    @abstractmethod
    def click(self, x: int, y: int) -> None:
        """Perform a left mouse click at the given screen coordinates.

        Args:
            x: Horizontal pixel coordinate (0 <= x < screen width).
            y: Vertical pixel coordinate (0 <= y < screen height).

        Raises:
            ValueError: If coordinates are outside the valid screen bounds.
            EmergencyStopError: If the emergency fail-safe is triggered.
            DesktopAdapterError: If the click operation fails.
        """

    @abstractmethod
    def double_click(self, x: int, y: int) -> None:
        """Perform a left mouse double-click at the given screen coordinates.

        Args:
            x: Horizontal pixel coordinate (0 <= x < screen width).
            y: Vertical pixel coordinate (0 <= y < screen height).

        Raises:
            ValueError: If coordinates are outside the valid screen bounds.
            EmergencyStopError: If the emergency fail-safe is triggered.
            DesktopAdapterError: If the double-click operation fails.
        """

    @abstractmethod
    def right_click(self, x: int, y: int) -> None:
        """Perform a right mouse click at the given screen coordinates.

        Args:
            x: Horizontal pixel coordinate (0 <= x < screen width).
            y: Vertical pixel coordinate (0 <= y < screen height).

        Raises:
            ValueError: If coordinates are outside the valid screen bounds.
            EmergencyStopError: If the emergency fail-safe is triggered.
            DesktopAdapterError: If the right-click operation fails.
        """

    @abstractmethod
    def drag_and_drop(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """Drag with the left mouse button from ``(x1, y1)`` to ``(x2, y2)``.

        Args:
            x1: Starting horizontal pixel coordinate.
            y1: Starting vertical pixel coordinate.
            x2: Target horizontal pixel coordinate.
            y2: Target vertical pixel coordinate.

        Raises:
            ValueError: If any coordinates are outside the valid screen bounds.
            EmergencyStopError: If the emergency fail-safe is triggered.
            DesktopAdapterError: If the drag-and-drop operation fails.
        """

    @abstractmethod
    def move_mouse(self, x: int, y: int) -> None:
        """Move the mouse cursor to the given screen coordinates.

        Args:
            x: Horizontal pixel coordinate (0 <= x < screen width).
            y: Vertical pixel coordinate (0 <= y < screen height).

        Raises:
            ValueError: If coordinates are outside the valid screen bounds.
            EmergencyStopError: If the emergency fail-safe is triggered.
            DesktopAdapterError: If moving the cursor fails.
        """

    @abstractmethod
    def type_text(self, text: str) -> None:
        """Type the given text string using simulated keyboard input.

        Args:
            text: The text to type.

        Raises:
            ValueError: If ``text`` is empty.
            EmergencyStopError: If the emergency fail-safe is triggered.
            DesktopAdapterError: If typing fails.
        """

    @abstractmethod
    def press_key(self, key: str) -> None:
        """Press and release a single keyboard key.

        Args:
            key: Key name (e.g. ``"enter"``, ``"tab"``, ``"escape"``).

        Raises:
            ValueError: If ``key`` is empty or whitespace.
            EmergencyStopError: If the emergency fail-safe is triggered.
            DesktopAdapterError: If the key press fails.
        """

    @abstractmethod
    def hotkey(self, *keys: str) -> None:
        """Execute a keyboard shortcut by pressing multiple keys together.

        Args:
            *keys: Sequence of key names (e.g. ``"ctrl"``, ``"c"``).

        Raises:
            ValueError: If no keys are provided or any key is empty.
            EmergencyStopError: If the emergency fail-safe is triggered.
            DesktopAdapterError: If the hotkey operation fails.
        """

    @abstractmethod
    def scroll(self, x: int, y: int, direction: ScrollDirection, amount: int) -> None:
        """Scroll vertically up or down at the given screen coordinates.

        Args:
            x: Horizontal pixel coordinate (0 <= x < screen width).
            y: Vertical pixel coordinate (0 <= y < screen height).
            direction: ``"up"`` or ``"down"``.
            amount: Positive number of scroll steps/clicks.

        Raises:
            ValueError: If coordinates are out of bounds, ``direction`` is invalid,
                or ``amount <= 0``.
            EmergencyStopError: If the emergency fail-safe is triggered.
            DesktopAdapterError: If the scroll operation fails.
        """
