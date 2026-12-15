"""Core types and protocols for the ScreenAgent-inspired agent loop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from PIL import Image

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

RawAction = Action | dict[str, Any]


@dataclass(frozen=True)
class ActionResult:
    """Outcome of executing a single ``Action``."""

    action: Action
    success: bool
    error: str | None = None


class Verdict(str, Enum):
    """Evaluation verdict after executing actions for a subtask."""

    SUCCESS = "success"
    RETRY = "retry"
    REPLAN = "replan"


@dataclass(frozen=True)
class Evaluation:
    """Result of evaluating a subtask execution step."""

    verdict: Verdict
    advice: str | None = None


@dataclass(frozen=True)
class Observation:
    """Screen observation at a given loop step."""

    screenshot: Image.Image
    step_index: int
    change_ratio: float | None = None


@dataclass(frozen=True)
class HistoryEntry:
    """Immutable record of a previously executed step for actor context."""

    step_index: int
    subtask: str
    actions: tuple[Action, ...]
    results: tuple[ActionResult, ...]
    verdict: Verdict
    advice: str | None = None


@dataclass(frozen=True)
class ActorContext:
    """Structured, immutable context passed to ``Actor.act``."""

    observation: Observation
    history: tuple[HistoryEntry, ...] = ()


@dataclass(frozen=True)
class HistoryRedactionPolicy:
    """Explicit allowlist policy for model-facing history serialization.

    Defaults are privacy-preserving: free-text fields (``subtask``,
    ``advice``, ``error``), typed text, and key names are redacted unless
    explicitly enabled. Generic automatic redaction cannot detect every
    possible secret; this policy enforces structural field-level redaction.
    """

    include_subtask: bool = False
    include_advice: bool = False
    include_errors: bool = False
    include_key_names: bool = False
    include_text: bool = False
    text_redactor: Callable[[str], str] | None = None


def _redact_text(value: str, allowed: bool, redactor: Callable[[str], str] | None) -> str:
    if not allowed:
        return "[REDACTED]"
    return redactor(value) if redactor is not None else value


def _serialize_action_for_model(
    action: Action,
    policy: HistoryRedactionPolicy,
) -> dict[str, Any]:
    """Serialize a single ``Action`` using an explicit field allowlist."""
    base: dict[str, Any] = {"type": action.type}
    if isinstance(action, (ClickAction, DoubleClickAction, RightClickAction, MoveMouseAction)):
        base["x"] = action.x
        base["y"] = action.y
    elif isinstance(action, DragAndDropAction):
        base["x1"] = action.x1
        base["y1"] = action.y1
        base["x2"] = action.x2
        base["y2"] = action.y2
    elif isinstance(action, ScrollAction):
        base["x"] = action.x
        base["y"] = action.y
        base["direction"] = action.direction
        base["amount"] = action.amount
    elif isinstance(action, TypeTextAction):
        base["text"] = _redact_text(action.text, policy.include_text, policy.text_redactor)
    elif isinstance(action, PressKeyAction):
        base["key"] = _redact_text(action.key, policy.include_key_names, policy.text_redactor)
    elif isinstance(action, HotkeyAction):
        base["keys"] = [
            _redact_text(k, policy.include_key_names, policy.text_redactor)
            for k in action.keys
        ]
    return base


def serialize_history_for_model(
    history: tuple[HistoryEntry, ...],
    *,
    policy: HistoryRedactionPolicy | None = None,
) -> list[dict[str, Any]]:
    """Serialize execution history for model providers using an explicit allowlist.

    Does not mutate internal ``HistoryEntry``, ``Action``, or ``ActionResult``
    objects.
    """
    active_policy = policy if policy is not None else HistoryRedactionPolicy()
    serialized: list[dict[str, Any]] = []
    for entry in history:
        serialized.append(
            {
                "step_index": entry.step_index,
                "subtask": _redact_text(
                    entry.subtask, active_policy.include_subtask, active_policy.text_redactor
                ),
                "actions": [
                    _serialize_action_for_model(action, active_policy)
                    for action in entry.actions
                ],
                "results": [
                    {
                        "success": r.success,
                        "error": (
                            None
                            if r.error is None
                            else _redact_text(
                                r.error,
                                active_policy.include_errors,
                                active_policy.text_redactor,
                            )
                        ),
                    }
                    for r in entry.results
                ],
                "verdict": entry.verdict.value,
                "advice": (
                    None
                    if entry.advice is None
                    else _redact_text(
                        entry.advice, active_policy.include_advice, active_policy.text_redactor
                    )
                ),
            }
        )
    return serialized


class Planner(Protocol):
    """Breaks a high-level task into ordered subtasks."""

    def plan(self, task: str, advice: str | None) -> list[str]:
        """Return a list of subtasks to accomplish ``task``."""


class Actor(Protocol):
    """Selects concrete GUI actions for a subtask given the current context."""

    def act(
        self,
        subtask: str,
        context: ActorContext,
        advice: str | None,
    ) -> list[RawAction]:
        """Return raw action payloads or validated ``Action`` instances."""


class Evaluator(Protocol):
    """Evaluates whether a subtask succeeded based on before/after observations."""

    def evaluate(
        self,
        subtask: str,
        before: Observation,
        after: Observation,
        results: list[ActionResult],
    ) -> Evaluation:
        """Return an ``Evaluation`` verdict and optional advice."""
