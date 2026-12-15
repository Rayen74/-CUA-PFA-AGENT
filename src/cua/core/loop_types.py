"""Core types and protocols for the ScreenAgent-inspired agent loop."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from PIL import Image

from cua.core.action_schema import Action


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


class Planner(Protocol):
    """Breaks a high-level task into ordered subtasks."""

    def plan(self, task: str, advice: str | None) -> list[str]:
        """Return a list of subtasks to accomplish ``task``."""


class Actor(Protocol):
    """Selects concrete GUI actions for a subtask given the current observation."""

    def act(
        self,
        subtask: str,
        observation: Observation,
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
