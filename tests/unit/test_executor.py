"""Unit tests for cua.execution.executor."""

from __future__ import annotations

import pytest
from PIL import Image

from cua.core.action_schema import (
    ClickAction,
    DoubleClickAction,
    DragAndDropAction,
    HotkeyAction,
    MoveMouseAction,
    PressKeyAction,
    RightClickAction,
    ScrollAction,
    TypeTextAction,
)
from cua.execution.executor import ActionResult, Executor
from cua.platforms.base import (
    DesktopAdapter,
    DesktopAdapterError,
    EmergencyStopError,
    ScreenSize,
    ScrollDirection,
)


class FakeAdapter(DesktopAdapter):
    """In-memory DesktopAdapter recording calls and optionally raising errors."""

    def __init__(self, error_to_raise: BaseException | None = None) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.error_to_raise = error_to_raise

    def _record(self, name: str, *args: object) -> None:
        self.calls.append((name, args))
        if self.error_to_raise is not None:
            raise self.error_to_raise

    def capture_screen(self) -> Image.Image:
        return Image.new("RGB", (100, 100))

    def get_screen_size(self) -> ScreenSize:
        return (1920, 1080)

    def click(self, x: int, y: int) -> None:
        self._record("click", x, y)

    def double_click(self, x: int, y: int) -> None:
        self._record("double_click", x, y)

    def right_click(self, x: int, y: int) -> None:
        self._record("right_click", x, y)

    def drag_and_drop(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self._record("drag_and_drop", x1, y1, x2, y2)

    def move_mouse(self, x: int, y: int) -> None:
        self._record("move_mouse", x, y)

    def type_text(self, text: str) -> None:
        self._record("type_text", text)

    def press_key(self, key: str) -> None:
        self._record("press_key", key)

    def hotkey(self, *keys: str) -> None:
        self._record("hotkey", *keys)

    def scroll(self, x: int, y: int, direction: ScrollDirection, amount: int) -> None:
        self._record("scroll", x, y, direction, amount)


class TestExecutorDispatch:
    """Verify every action dispatches to the matching DesktopAdapter method."""

    @pytest.mark.parametrize(
        ("action", "expected_call"),
        [
            (ClickAction(x=10, y=20), ("click", (10, 20))),
            (DoubleClickAction(x=11, y=21), ("double_click", (11, 21))),
            (RightClickAction(x=12, y=22), ("right_click", (12, 22))),
            (MoveMouseAction(x=13, y=23), ("move_mouse", (13, 23))),
            (DragAndDropAction(x1=1, y1=2, x2=3, y2=4), ("drag_and_drop", (1, 2, 3, 4))),
            (TypeTextAction(text="hello"), ("type_text", ("hello",))),
            (PressKeyAction(key="enter"), ("press_key", ("enter",))),
            (HotkeyAction(keys=["ctrl", "c"]), ("hotkey", ("ctrl", "c"))),
            (ScrollAction(x=5, y=6, direction="up", amount=3), ("scroll", (5, 6, "up", 3))),
        ],
    )
    def test_execute_dispatches_each_action(
        self, action: object, expected_call: tuple[str, tuple[object, ...]]
    ) -> None:
        adapter = FakeAdapter()
        executor = Executor(adapter)
        result = executor.execute(action)  # type: ignore[arg-type]
        assert result == ActionResult(action=action, success=True, error=None)  # type: ignore[arg-type]
        assert adapter.calls == [expected_call]


class TestExecutorErrors:
    """Verify error handling and EmergencyStopError propagation."""

    @pytest.mark.parametrize(
        ("exc", "expected_msg"),
        [
            (ValueError("out of bounds"), "out of bounds"),
            (DesktopAdapterError("display failed"), "display failed"),
        ],
    )
    def test_recoverable_errors_return_failure_result(
        self, exc: Exception, expected_msg: str
    ) -> None:
        adapter = FakeAdapter(error_to_raise=exc)
        executor = Executor(adapter)
        action = ClickAction(x=10, y=20)
        result = executor.execute(action)
        assert result.success is False
        assert result.error == expected_msg
        assert result.action == action

    def test_emergency_stop_error_propagates(self) -> None:
        adapter = FakeAdapter(error_to_raise=EmergencyStopError("corner"))
        executor = Executor(adapter)
        with pytest.raises(EmergencyStopError, match="corner"):
            executor.execute(ClickAction(x=10, y=20))
