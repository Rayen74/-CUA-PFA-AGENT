"""Unit tests for DesktopAdapter and WindowsDesktopAdapter.

All screen capture, mouse, and keyboard operations are mocked so no real
GUI interactions occur during automated testing.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cua.platforms.windows.dpi as win_dpi  # isort: skip - must precede pyautogui
import pyautogui
import pytest
from PIL import Image

import cua.platforms.windows.adapter as win_adapter
from cua.platforms.base import (
    DesktopAdapter,
    DesktopAdapterError,
    EmergencyStopError,
)
from cua.platforms.windows.adapter import WindowsDesktopAdapter


def _make_fake_mss(width: int = 1920, height: int = 1080) -> MagicMock:
    """Create a mock mss context manager returning a synthetic primary monitor."""
    sct = MagicMock()
    sct.monitors = [
        {"left": 0, "top": 0, "width": width, "height": height},
        {"left": 0, "top": 0, "width": width, "height": height},
    ]
    sct.grab.return_value = SimpleNamespace(
        size=(width, height),
        bgra=b"\x00\x00\x00\xff" * (width * height),
    )
    cm = MagicMock()
    cm.__enter__.return_value = sct
    cm.__exit__.return_value = False
    return cm


class TestDesktopAdapterInterface:
    """Verify abstract-method enforcement and exception hierarchy."""

    def test_cannot_instantiate_abstract_base(self) -> None:
        with pytest.raises(TypeError):
            DesktopAdapter()  # type: ignore[abstract]

    def test_incomplete_subclass_raises_type_error(self) -> None:
        class IncompleteAdapter(DesktopAdapter):
            def get_screen_size(self):
                return (800, 600)

        with pytest.raises(TypeError):
            IncompleteAdapter()  # type: ignore[abstract]

    def test_windows_adapter_implements_desktop_adapter(self) -> None:
        adapter = WindowsDesktopAdapter()
        assert isinstance(adapter, DesktopAdapter)

    def test_emergency_stop_error_is_not_desktop_adapter_error(self) -> None:
        assert not issubclass(EmergencyStopError, DesktopAdapterError)
        with pytest.raises(EmergencyStopError):
            try:
                raise EmergencyStopError("stop")
            except DesktopAdapterError:
                pytest.fail("EmergencyStopError must not be caught by DesktopAdapterError")


class TestWindowsDPIAwareness:
    """Verify Per-Monitor DPI awareness initialization and error handling."""

    def test_dpi_success_s_ok(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(win_dpi, "_DPI_INITIALIZED", False)
        fake_shcore = MagicMock()
        fake_shcore.SetProcessDpiAwareness.return_value = 0
        fake_windll = SimpleNamespace(shcore=fake_shcore)
        monkeypatch.setattr(win_dpi.ctypes, "windll", fake_windll, raising=False)

        win_dpi.ensure_windows_dpi_awareness()
        assert win_dpi._DPI_INITIALIZED is True
        fake_shcore.SetProcessDpiAwareness.assert_called_once_with(2)

    def test_dpi_already_configured_per_monitor_succeeds(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(win_dpi, "_DPI_INITIALIZED", False)
        fake_shcore = MagicMock()
        fake_shcore.SetProcessDpiAwareness.return_value = win_dpi._E_ACCESSDENIED

        def fake_get_awareness(_proc: int, out_ptr: object) -> int:
            out_ptr._obj.value = 2  # type: ignore[attr-defined]
            return 0

        fake_shcore.GetProcessDpiAwareness.side_effect = fake_get_awareness
        fake_windll = SimpleNamespace(shcore=fake_shcore)
        monkeypatch.setattr(win_dpi.ctypes, "windll", fake_windll, raising=False)

        win_dpi.ensure_windows_dpi_awareness()
        assert win_dpi._DPI_INITIALIZED is True
        fake_shcore.GetProcessDpiAwareness.assert_called_once()

    @pytest.mark.parametrize("active_mode", [0, 1])
    def test_dpi_e_accessdenied_with_non_per_monitor_mode_raises(
        self, monkeypatch: pytest.MonkeyPatch, active_mode: int
    ) -> None:
        monkeypatch.setattr(win_dpi, "_DPI_INITIALIZED", False)
        fake_shcore = MagicMock()
        fake_shcore.SetProcessDpiAwareness.return_value = win_dpi._E_ACCESSDENIED

        def fake_get_awareness(_proc: int, out_ptr: object) -> int:
            out_ptr._obj.value = active_mode  # type: ignore[attr-defined]
            return 0

        fake_shcore.GetProcessDpiAwareness.side_effect = fake_get_awareness
        fake_windll = SimpleNamespace(shcore=fake_shcore)
        monkeypatch.setattr(win_dpi.ctypes, "windll", fake_windll, raising=False)

        with pytest.raises(DesktopAdapterError, match=f"active mode is {active_mode}"):
            win_dpi.ensure_windows_dpi_awareness()

    def test_dpi_api_unavailable_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(win_dpi, "_DPI_INITIALIZED", False)
        fake_shcore = MagicMock()
        fake_shcore.SetProcessDpiAwareness.side_effect = AttributeError("no shcore")
        fake_windll = SimpleNamespace(shcore=fake_shcore)
        monkeypatch.setattr(win_dpi.ctypes, "windll", fake_windll, raising=False)

        with pytest.raises(DesktopAdapterError, match="unavailable"):
            win_dpi.ensure_windows_dpi_awareness()

    def test_dpi_init_failure_hresult_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(win_dpi, "_DPI_INITIALIZED", False)
        fake_shcore = MagicMock()
        fake_shcore.SetProcessDpiAwareness.return_value = -2147024809  # E_INVALIDARG
        fake_windll = SimpleNamespace(shcore=fake_shcore)
        monkeypatch.setattr(win_dpi.ctypes, "windll", fake_windll, raising=False)

        with pytest.raises(DesktopAdapterError, match="failed with HRESULT"):
            win_dpi.ensure_windows_dpi_awareness()


class TestWindowsDesktopAdapterScreen:
    """Verify screen capture, screen size reporting, and coordinate alignment."""

    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_get_screen_size(self, mock_mss: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        assert adapter.get_screen_size() == (1920, 1080)

    @patch("cua.platforms.windows.adapter.pyautogui.size", return_value=(1920, 1080))
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_verify_coordinate_alignment_success(
        self, mock_mss: MagicMock, _mock_pg_size: MagicMock
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        assert adapter.verify_coordinate_alignment() == (1920, 1080)

    @patch("cua.platforms.windows.adapter.pyautogui.size", return_value=(1536, 864))
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_verify_coordinate_alignment_mismatch_raises(
        self, mock_mss: MagicMock, _mock_pg_size: MagicMock
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        with pytest.raises(DesktopAdapterError, match="Coordinate mismatch"):
            adapter.verify_coordinate_alignment()

    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_capture_screen_returns_rgb_pil_image(self, mock_mss: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1280, 720)
        adapter = WindowsDesktopAdapter()
        img = adapter.capture_screen()
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"
        assert img.size == (1280, 720)

    @patch("cua.platforms.windows.adapter.mss.mss", side_effect=RuntimeError("display error"))
    def test_capture_screen_wraps_errors(self, _mock_mss: MagicMock) -> None:
        adapter = WindowsDesktopAdapter()
        with pytest.raises(DesktopAdapterError, match="Failed to capture screen"):
            adapter.capture_screen()


class TestWindowsDesktopAdapterMouse:
    """Verify mouse operations, coordinate validation, and fail-safe handling."""

    @patch("cua.platforms.windows.adapter.pyautogui.click")
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_click_valid_coordinates(self, mock_mss: MagicMock, mock_click: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        adapter.click(100, 200)
        mock_click.assert_called_once_with(x=100, y=200)

    @patch("cua.platforms.windows.adapter.pyautogui.doubleClick")
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_double_click_valid_coordinates(
        self, mock_mss: MagicMock, mock_double_click: MagicMock
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        adapter.double_click(300, 400)
        mock_double_click.assert_called_once_with(x=300, y=400)

    @patch("cua.platforms.windows.adapter.pyautogui.moveTo")
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_move_mouse_valid_coordinates(
        self, mock_mss: MagicMock, mock_move: MagicMock
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        adapter.move_mouse(500, 600)
        mock_move.assert_called_once_with(x=500, y=600)

    @patch("cua.platforms.windows.adapter.pyautogui.rightClick")
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_right_click_valid_coordinates(
        self, mock_mss: MagicMock, mock_right_click: MagicMock
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        adapter.right_click(250, 350)
        mock_right_click.assert_called_once_with(x=250, y=350)

    @patch("cua.platforms.windows.adapter.pyautogui.mouseUp")
    @patch("cua.platforms.windows.adapter.pyautogui.mouseDown")
    @patch("cua.platforms.windows.adapter.pyautogui.moveTo")
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_drag_and_drop_valid_coordinates(
        self,
        mock_mss: MagicMock,
        mock_move: MagicMock,
        mock_down: MagicMock,
        mock_up: MagicMock,
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        adapter.drag_and_drop(100, 200, 400, 500)
        assert mock_move.call_args_list[0].kwargs == {"x": 100, "y": 200}
        mock_down.assert_called_once_with(x=100, y=200, button="left")
        assert mock_move.call_args_list[1].kwargs == {"x": 400, "y": 500, "duration": 0.5}
        mock_up.assert_called_once_with(button="left")

    @patch("cua.platforms.windows.adapter.pyautogui.mouseDown")
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_drag_and_drop_invalid_coordinates_raises_before_acting(
        self, mock_mss: MagicMock, mock_down: MagicMock
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError):
            adapter.drag_and_drop(100, 200, 0, 0)
        mock_down.assert_not_called()

    @patch("cua.platforms.windows.adapter.pyautogui.mouseUp")
    @patch("cua.platforms.windows.adapter.pyautogui.mouseDown")
    @patch(
        "cua.platforms.windows.adapter.pyautogui.moveTo",
        side_effect=[None, pyautogui.FailSafeException("corner")],
    )
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_drag_and_drop_releases_button_on_emergency_stop(
        self,
        mock_mss: MagicMock,
        _mock_move: MagicMock,
        _mock_down: MagicMock,
        mock_up: MagicMock,
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        with pytest.raises(EmergencyStopError):
            adapter.drag_and_drop(100, 200, 400, 500)
        mock_up.assert_called_once_with(button="left")

    @patch("cua.platforms.windows.adapter.pyautogui.platformModule._mouseUp")
    @patch("cua.platforms.windows.adapter.pyautogui.mouseDown")
    @patch(
        "cua.platforms.windows.adapter.pyautogui.position",
        return_value=(0, 0),
    )
    @patch(
        "cua.platforms.windows.adapter.pyautogui.moveTo",
        side_effect=[None, pyautogui.FailSafeException("corner")],
    )
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_drag_and_drop_real_mouseup_releases_at_origin_and_restores_failsafe(
        self,
        mock_mss: MagicMock,
        _mock_move: MagicMock,
        _mock_pos: MagicMock,
        _mock_down: MagicMock,
        mock_platform_up: MagicMock,
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        pyautogui.FAILSAFE = True
        with pytest.raises(EmergencyStopError):
            adapter.drag_and_drop(100, 200, 400, 500)
        mock_platform_up.assert_called_once()
        assert pyautogui.FAILSAFE is True

    @patch(
        "cua.platforms.windows.adapter.pyautogui.rightClick",
        side_effect=pyautogui.FailSafeException("corner"),
    )
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_right_click_failsafe(self, mock_mss: MagicMock, _mock: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        with pytest.raises(EmergencyStopError):
            WindowsDesktopAdapter().right_click(100, 200)

    @pytest.mark.parametrize(
        "x,y",
        [
            (0, 0),
            (-1, 0),
            (0, -1),
            (1920, 100),
            (100, 1080),
            (True, 100),
            (10.5, 100),
        ],
    )
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_invalid_coordinates_raise_value_error(
        self, mock_mss: MagicMock, x: object, y: object
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError):
            adapter.click(x, y)  # type: ignore[arg-type]

    @patch("cua.platforms.windows.adapter.pyautogui.click", side_effect=RuntimeError("io error"))
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_mouse_error_wrapped_in_adapter_error(
        self, mock_mss: MagicMock, _mock_click: MagicMock
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        with pytest.raises(DesktopAdapterError, match="Click at"):
            adapter.click(10, 10)


class TestWindowsDesktopAdapterFailSafe:
    """Verify EmergencyStopError propagation across all 7 input operations."""

    @patch(
        "cua.platforms.windows.adapter.pyautogui.click",
        side_effect=pyautogui.FailSafeException("corner"),
    )
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_click_failsafe(self, mock_mss: MagicMock, _mock: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        with pytest.raises(EmergencyStopError):
            WindowsDesktopAdapter().click(10, 10)

    @patch(
        "cua.platforms.windows.adapter.pyautogui.doubleClick",
        side_effect=pyautogui.FailSafeException("corner"),
    )
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_double_click_failsafe(self, mock_mss: MagicMock, _mock: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        with pytest.raises(EmergencyStopError):
            WindowsDesktopAdapter().double_click(10, 10)

    @patch(
        "cua.platforms.windows.adapter.pyautogui.moveTo",
        side_effect=pyautogui.FailSafeException("corner"),
    )
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_move_mouse_failsafe(self, mock_mss: MagicMock, _mock: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        with pytest.raises(EmergencyStopError):
            WindowsDesktopAdapter().move_mouse(10, 10)

    @patch(
        "cua.platforms.windows.adapter.pyautogui.failSafeCheck",
        side_effect=pyautogui.FailSafeException("corner"),
    )
    def test_type_text_failsafe(self, _mock: MagicMock) -> None:
        with pytest.raises(EmergencyStopError):
            WindowsDesktopAdapter().type_text("hello")

    @patch(
        "cua.platforms.windows.adapter.pyautogui.press",
        side_effect=pyautogui.FailSafeException("corner"),
    )
    def test_press_key_failsafe(self, _mock: MagicMock) -> None:
        with pytest.raises(EmergencyStopError):
            WindowsDesktopAdapter().press_key("enter")

    @patch(
        "cua.platforms.windows.adapter.pyautogui.hotkey",
        side_effect=pyautogui.FailSafeException("corner"),
    )
    def test_hotkey_failsafe(self, _mock: MagicMock) -> None:
        with pytest.raises(EmergencyStopError):
            WindowsDesktopAdapter().hotkey("ctrl", "c")

    @patch(
        "cua.platforms.windows.adapter.pyautogui.scroll",
        side_effect=pyautogui.FailSafeException("corner"),
    )
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_scroll_failsafe(self, mock_mss: MagicMock, _mock: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        with pytest.raises(EmergencyStopError):
            WindowsDesktopAdapter().scroll(500, 500, "up", 3)


class TestWindowsDesktopAdapterKeyboard:
    """Verify Unicode typing, key presses, and hotkeys."""

    @patch("cua.platforms.windows.adapter._send_unicode_text")
    @patch("cua.platforms.windows.adapter.pyautogui.failSafeCheck")
    def test_type_text_ascii_and_unicode(
        self, _mock_fs: MagicMock, mock_send: MagicMock
    ) -> None:
        adapter = WindowsDesktopAdapter()
        text = "Café € résumé 🚀"
        adapter.type_text(text)
        mock_send.assert_called_once_with(text)

    @patch("cua.platforms.windows.adapter.pyautogui.press")
    @patch("cua.platforms.windows.adapter._send_unicode_text")
    @patch("cua.platforms.windows.adapter.pyautogui.failSafeCheck")
    def test_type_text_chunks_and_converts_newline_tab(
        self, mock_fs: MagicMock, mock_send: MagicMock, mock_press: MagicMock
    ) -> None:
        adapter = WindowsDesktopAdapter()
        # 20 chars (> _TYPE_CHUNK_SIZE=16) + \n + \t + emoji
        adapter.type_text("abcdefghijklmnopqrst\n\t🚀")
        assert mock_send.call_args_list[0].args == ("abcdefghijklmnop",)
        assert mock_send.call_args_list[1].args == ("qrst",)
        assert mock_send.call_args_list[2].args == ("🚀",)
        assert mock_press.call_args_list[0].args == ("enter",)
        assert mock_press.call_args_list[1].args == ("tab",)
        assert mock_fs.call_count == 5

    def test_send_input_struct_size_64bit(self) -> None:
        import ctypes
        import struct

        if struct.calcsize("P") == 8:
            assert ctypes.sizeof(win_adapter._INPUT) == 40

    def test_send_unicode_text_uses_sendinput(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[int] = []

        def fake_send_input(count: int, _ptr: object, _size: int) -> int:
            calls.append(count)
            return count

        fake_user32 = SimpleNamespace(SendInput=fake_send_input)
        monkeypatch.setattr(win_adapter.ctypes, "windll", SimpleNamespace(user32=fake_user32))

        # "é" (1 UTF-16 unit) + "🚀" (2 UTF-16 units = surrogate pair) -> 3 units * 2 events = 6
        win_adapter._send_unicode_text("é🚀")
        assert calls == [6]

    def test_type_empty_text_raises_value_error(self) -> None:
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError):
            adapter.type_text("")

    @patch("cua.platforms.windows.adapter.pyautogui.press")
    def test_press_key(self, mock_press: MagicMock) -> None:
        adapter = WindowsDesktopAdapter()
        adapter.press_key("enter")
        mock_press.assert_called_once_with("enter")

    def test_press_empty_key_raises_value_error(self) -> None:
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError):
            adapter.press_key("   ")

    @patch("cua.platforms.windows.adapter.pyautogui.press")
    def test_press_unknown_key_raises_before_sending(self, mock_press: MagicMock) -> None:
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError, match="Unknown key"):
            adapter.press_key("not_a_real_key")
        mock_press.assert_not_called()

    @patch("cua.platforms.windows.adapter.pyautogui.hotkey")
    def test_hotkey(self, mock_hotkey: MagicMock) -> None:
        adapter = WindowsDesktopAdapter()
        adapter.hotkey("ctrl", "c")
        mock_hotkey.assert_called_once_with("ctrl", "c")

    def test_hotkey_empty_raises_value_error(self) -> None:
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError):
            adapter.hotkey()

    @patch("cua.platforms.windows.adapter.pyautogui.hotkey")
    def test_hotkey_unknown_key_raises_before_sending(self, mock_hotkey: MagicMock) -> None:
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError, match="Unknown hotkey"):
            adapter.hotkey("ctrl", "invalid_key")
        mock_hotkey.assert_not_called()


class TestWindowsDesktopAdapterScroll:
    """Verify scroll coordinates, direction, and amount validation."""

    @patch("cua.platforms.windows.adapter.pyautogui.scroll")
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_scroll_up(self, mock_mss: MagicMock, mock_scroll: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        adapter.scroll(500, 500, "up", 5)
        mock_scroll.assert_called_once_with(600, x=500, y=500)

    @patch("cua.platforms.windows.adapter.pyautogui.scroll")
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_scroll_down(self, mock_mss: MagicMock, mock_scroll: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        adapter.scroll(500, 500, "down", 3)
        mock_scroll.assert_called_once_with(-360, x=500, y=500)

    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_scroll_invalid_coordinates_raises_value_error(self, mock_mss: MagicMock) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError):
            adapter.scroll(-10, 500, "up", 3)

    @pytest.mark.parametrize("direction", ["left", "right", "", "UP"])
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_invalid_scroll_direction_raises_value_error(
        self, mock_mss: MagicMock, direction: str
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError, match="Invalid scroll direction"):
            adapter.scroll(500, 500, direction, 3)  # type: ignore[arg-type]

    @pytest.mark.parametrize("amount", [0, -1, True, 1.5])
    @patch("cua.platforms.windows.adapter.mss.mss")
    def test_invalid_scroll_amount_raises_value_error(
        self, mock_mss: MagicMock, amount: object
    ) -> None:
        mock_mss.return_value = _make_fake_mss(1920, 1080)
        adapter = WindowsDesktopAdapter()
        with pytest.raises(ValueError, match="positive integer"):
            adapter.scroll(500, 500, "up", amount)  # type: ignore[arg-type]
