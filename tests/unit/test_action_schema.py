"""Unit tests for cua.core.action_schema."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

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
    parse_action,
)


class TestParseActionValid:
    """Verify valid payloads parse into the expected frozen Action models."""

    def test_click(self) -> None:
        action = parse_action({"type": "click", "x": 10, "y": 20})
        assert isinstance(action, ClickAction)
        assert (action.x, action.y) == (10, 20)

    def test_double_click(self) -> None:
        action = parse_action({"type": "double_click", "x": 0, "y": 5})
        assert isinstance(action, DoubleClickAction)

    def test_right_click(self) -> None:
        action = parse_action({"type": "right_click", "x": 100, "y": 200})
        assert isinstance(action, RightClickAction)

    def test_move_mouse(self) -> None:
        action = parse_action({"type": "move_mouse", "x": 50, "y": 60})
        assert isinstance(action, MoveMouseAction)

    def test_drag_and_drop(self) -> None:
        action = parse_action({"type": "drag_and_drop", "x1": 1, "y1": 2, "x2": 3, "y2": 4})
        assert isinstance(action, DragAndDropAction)
        assert (action.x1, action.y1, action.x2, action.y2) == (1, 2, 3, 4)

    def test_type_text_allows_spaces_and_newlines(self) -> None:
        action = parse_action({"type": "type_text", "text": "   \nhello\n"})
        assert isinstance(action, TypeTextAction)
        assert action.text == "   \nhello\n"

    def test_press_key(self) -> None:
        action = parse_action({"type": "press_key", "key": "enter"})
        assert isinstance(action, PressKeyAction)

    def test_hotkey(self) -> None:
        action = parse_action({"type": "hotkey", "keys": ["ctrl", "c"]})
        assert isinstance(action, HotkeyAction)
        assert action.keys == ["ctrl", "c"]

    def test_scroll(self) -> None:
        action = parse_action({"type": "scroll", "x": 10, "y": 20, "direction": "up", "amount": 5})
        assert isinstance(action, ScrollAction)
        assert (action.direction, action.amount) == ("up", 5)

    def test_action_is_frozen(self) -> None:
        action = parse_action({"type": "click", "x": 10, "y": 20})
        with pytest.raises(ValidationError):
            action.x = 99  # type: ignore[misc]


class TestParseActionInvalid:
    """Verify invalid payloads are rejected strictly."""

    def test_unknown_field_rejected(self) -> None:
        with pytest.raises(ValidationError):
            parse_action({"type": "click", "x": 10, "y": 20, "extra": 1})

    def test_unknown_type_rejected(self) -> None:
        with pytest.raises(ValidationError):
            parse_action({"type": "abc", "x": 10, "y": 20})

    @pytest.mark.parametrize("bad_x", ["10", -1, 1.5, True])
    def test_invalid_x_rejected(self, bad_x: object) -> None:
        with pytest.raises(ValidationError):
            parse_action({"type": "click", "x": bad_x, "y": 20})

    def test_empty_text_rejected(self) -> None:
        with pytest.raises(ValidationError):
            parse_action({"type": "type_text", "text": ""})

    def test_hotkey_single_key_rejected(self) -> None:
        with pytest.raises(ValidationError):
            parse_action({"type": "hotkey", "keys": ["ctrl"]})

    @pytest.mark.parametrize("amount", [0, 21])
    def test_scroll_amount_out_of_range_rejected(self, amount: int) -> None:
        with pytest.raises(ValidationError):
            parse_action(
                {"type": "scroll", "x": 10, "y": 20, "direction": "down", "amount": amount}
            )
