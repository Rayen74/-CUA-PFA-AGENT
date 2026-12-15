"""Core types and protocols for the ScreenAgent-inspired agent loop."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from PIL import Image

from cua.core.action_schema import Action, TypeTextAction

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


def serialize_history_for_model(
    history: tuple[HistoryEntry, ...],
    *,
    redact_text: bool = True,
) -> list[dict[str, Any]]:
    """Serialize execution history for future model providers with optional redaction.

    Does not mutate the internal ``HistoryEntry`` records. When ``redact_text``
    is ``True``, raw ``type_text`` payloads are replaced with ``"[REDACTED]"``.
    """
    serialized: list[dict[str, Any]] = []
    for entry in history:
        actions_out: list[dict[str, Any]] = []
        for action in entry.actions:
            data = action.model_dump()
            if redact_text and isinstance(action, TypeTextAction):
                data["text"] = "[REDACTED]"
            actions_out.append(data)

        serialized.append(
            {
                "step_index": entry.step_index,
                "subtask": entry.subtask,
                "actions": actions_out,
                "results": [
                    {"success": r.success, "error": r.error} for r in entry.results
                ],
                "verdict": entry.verdict.value,
                "advice": entry.advice,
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
    ) -> list[Action]:
        """Return the list of actions to execute for ``subtask``."""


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
