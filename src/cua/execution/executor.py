"""Dispatches validated actions to a DesktopAdapter."""

from __future__ import annotations

from dataclasses import dataclass

from cua.core.action_schema import (
    Action,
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
from cua.platforms.base import DesktopAdapter, DesktopAdapterError


@dataclass(frozen=True)
class ActionResult:
    """Outcome of executing a single ``Action``."""

    action: Action
    success: bool
    error: str | None = None


class Executor:
    """Executes typed ``Action`` instances on a ``DesktopAdapter``."""

    def __init__(self, adapter: DesktopAdapter) -> None:
        self._adapter = adapter

    def execute(self, action: Action) -> ActionResult:
        """Execute ``action`` and return an ``ActionResult``.

        ``ValueError`` and ``DesktopAdapterError`` are converted into
        ``ActionResult(success=False, error=...)``. ``EmergencyStopError`` is
        intentionally never caught.
        """
        try:
            self._dispatch(action)
        except (ValueError, DesktopAdapterError) as exc:
            return ActionResult(action=action, success=False, error=str(exc))
        return ActionResult(action=action, success=True, error=None)

    def _dispatch(self, action: Action) -> None:
        if isinstance(action, ClickAction):
            self._adapter.click(action.x, action.y)
        elif isinstance(action, DoubleClickAction):
            self._adapter.double_click(action.x, action.y)
        elif isinstance(action, RightClickAction):
            self._adapter.right_click(action.x, action.y)
        elif isinstance(action, MoveMouseAction):
            self._adapter.move_mouse(action.x, action.y)
        elif isinstance(action, DragAndDropAction):
            self._adapter.drag_and_drop(action.x1, action.y1, action.x2, action.y2)
        elif isinstance(action, TypeTextAction):
            self._adapter.type_text(action.text)
        elif isinstance(action, PressKeyAction):
            self._adapter.press_key(action.key)
        elif isinstance(action, HotkeyAction):
            self._adapter.hotkey(*action.keys)
        elif isinstance(action, ScrollAction):
            self._adapter.scroll(action.x, action.y, action.direction, action.amount)
        else:
            raise ValueError(f"Unsupported action: {action!r}")  # noqa: TRY004
