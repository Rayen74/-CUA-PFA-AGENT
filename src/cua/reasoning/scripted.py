"""Scripted (non-LLM/VLM) implementations of Planner, Actor, and Evaluator."""

from __future__ import annotations

from cua.core.action_schema import Action
from cua.core.loop_types import (
    ActionResult,
    ActorContext,
    Evaluation,
    Observation,
    RawAction,
    Verdict,
)
from cua.verification.screen_diff import change_ratio


class ScriptedPlanner:
    """Returns a fixed list of subtasks."""

    def __init__(self, subtasks: list[str]) -> None:
        self._subtasks = list(subtasks)

    def plan(self, task: str, advice: str | None) -> list[str]:
        """Return the configured subtasks."""
        return list(self._subtasks)


class ScriptedActor:
    """Maps each subtask to a predefined list of actions."""

    def __init__(self, actions_by_subtask: dict[str, list[Action]]) -> None:
        self._actions_by_subtask = {k: list(v) for k, v in actions_by_subtask.items()}
        self.last_advice: str | None = None

    def act(
        self,
        subtask: str,
        context: ActorContext,
        advice: str | None,
    ) -> list[RawAction]:
        """Return the actions for ``subtask`` and record non-None ``advice``."""
        if advice is not None:
            self.last_advice = advice
        if subtask not in self._actions_by_subtask:
            raise ValueError(f"Unknown subtask for ScriptedActor: {subtask!r}")
        return list(self._actions_by_subtask[subtask])


class ScreenDiffEvaluator:
    """Evaluates subtask execution using action results and screenshot diff."""

    def __init__(self, threshold: float = 0.001) -> None:
        self._threshold = threshold

    def evaluate(
        self,
        subtask: str,
        before: Observation,
        after: Observation,
        results: list[ActionResult],
    ) -> Evaluation:
        """Return RETRY on action failure or unchanged screen, otherwise SUCCESS."""
        for result in results:
            if not result.success:
                return Evaluation(
                    verdict=Verdict.RETRY,
                    advice=result.error or "L'action a échoué.",
                )

        ratio = (
            after.change_ratio
            if after.change_ratio is not None
            else change_ratio(before.screenshot, after.screenshot)
        )
        if ratio <= self._threshold:
            return Evaluation(
                verdict=Verdict.RETRY,
                advice="L'écran n'a pas changé après l'action.",
            )

        return Evaluation(verdict=Verdict.SUCCESS, advice=None)
