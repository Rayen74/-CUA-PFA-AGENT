"""Structured Pydantic v2 schemas for desktop GUI actions."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

_ACTION_CONFIG = ConfigDict(extra="forbid", strict=True, frozen=True)


class _BaseAction(BaseModel):
    model_config = _ACTION_CONFIG


class ClickAction(_BaseAction):
    type: Literal["click"] = "click"
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class DoubleClickAction(_BaseAction):
    type: Literal["double_click"] = "double_click"
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class RightClickAction(_BaseAction):
    type: Literal["right_click"] = "right_click"
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class MoveMouseAction(_BaseAction):
    type: Literal["move_mouse"] = "move_mouse"
    x: int = Field(ge=0)
    y: int = Field(ge=0)


class DragAndDropAction(_BaseAction):
    type: Literal["drag_and_drop"] = "drag_and_drop"
    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(ge=0)
    y2: int = Field(ge=0)


class TypeTextAction(_BaseAction):
    type: Literal["type_text"] = "type_text"
    text: str = Field(min_length=1)


class PressKeyAction(_BaseAction):
    type: Literal["press_key"] = "press_key"
    key: str = Field(min_length=1)

    @field_validator("key")
    @classmethod
    def _key_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("key must not be empty or whitespace")
        return value


class HotkeyAction(_BaseAction):
    type: Literal["hotkey"] = "hotkey"
    keys: list[str] = Field(min_length=2)

    @field_validator("keys")
    @classmethod
    def _keys_must_not_be_blank(cls, value: list[str]) -> list[str]:
        if any(not item.strip() for item in value):
            raise ValueError("each key in hotkey must be non-empty")
        return value


class ScrollAction(_BaseAction):
    type: Literal["scroll"] = "scroll"
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    direction: Literal["up", "down"]
    amount: int = Field(ge=1, le=20)


Action = Annotated[
    ClickAction
    | DoubleClickAction
    | RightClickAction
    | MoveMouseAction
    | DragAndDropAction
    | TypeTextAction
    | PressKeyAction
    | HotkeyAction
    | ScrollAction,
    Field(discriminator="type"),
]

_ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


def parse_action(data: dict[str, Any]) -> Action:
    """Validate and parse a raw dictionary into a typed ``Action``."""
    return _ACTION_ADAPTER.validate_python(data)
