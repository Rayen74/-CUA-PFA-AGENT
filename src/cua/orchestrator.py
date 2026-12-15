"""Coordinates the plan-act-evaluate loop across agent components."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from pydantic import ValidationError

from cua.core.action_schema import Action, parse_action
from cua.core.loop_types import Actor, Evaluator, Observation, Planner, Verdict
from cua.execution.executor import ActionResult, Executor
from cua.platforms.base import DesktopAdapter
from cua.verification.screen_diff import change_ratio


class LoopState(str, Enum):
    """Execution states of the agent orchestrator loop."""

    PLANNING = "planning"
    ACTING = "acting"
    EVALUATING = "evaluating"
    FINISHED = "finished"
    FAILED = "failed"


@dataclass(frozen=True)
class Limits:
    """Bounded execution limits for the orchestrator loop."""

    max_retries_per_subtask: int = 2
    max_replans: int = 1
    max_total_steps: int = 30
    settle_delay: float = 0.5


@dataclass(frozen=True)
class StepRecord:
    """Recorded details of a single act-evaluate step."""

    subtask: str
    actions: list[Action]
    results: list[ActionResult]
    verdict: Verdict
    advice: str | None
    change_ratio: float


@dataclass(frozen=True)
class RunReport:
    """Final outcome and trace of an ``Orchestrator.run()`` execution."""

    state: LoopState
    failure_reason: str | None
    total_steps: int
    steps: list[StepRecord]


class Orchestrator:
    """Runs the plan -> act -> evaluate loop using a ``DesktopAdapter``."""

    def __init__(
        self,
        adapter: DesktopAdapter,
        planner: Planner,
        actor: Actor,
        evaluator: Evaluator,
        limits: Limits | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._adapter = adapter
        self._executor = Executor(adapter)
        self._planner = planner
        self._actor = actor
        self._evaluator = evaluator
        self._limits = limits if limits is not None else Limits()
        self._sleep = sleep

    def run(self, task: str) -> RunReport:
        """Execute ``task`` until FINISHED or FAILED and return a ``RunReport``."""
        steps: list[StepRecord] = []
        total_steps = 0
        replans = 0
        advice: str | None = None

        while True:
            # 1. PLANNING
            subtasks = self._planner.plan(task, advice)
            advice = None  # consumed by planner
            if not subtasks:
                return RunReport(
                    state=LoopState.FAILED,
                    failure_reason="Planner returned an empty subtask list.",
                    total_steps=total_steps,
                    steps=steps,
                )

            subtask_idx = 0
            retries = 0
            replan_requested = False

            while subtask_idx < len(subtasks):
                if total_steps >= self._limits.max_total_steps:
                    return RunReport(
                        state=LoopState.FAILED,
                        failure_reason="Maximum total steps reached.",
                        total_steps=total_steps,
                        steps=steps,
                    )

                total_steps += 1
                subtask = subtasks[subtask_idx]

                # 2. ACTING
                before_img = self._adapter.capture_screen()
                before_obs = Observation(screenshot=before_img, step_index=total_steps)

                raw_actions = self._actor.act(subtask, before_obs, advice)
                advice = None  # consumed by actor

                validation_error: str | None = None
                actions: list[Action] = []
                if not raw_actions:
                    validation_error = "Actor returned an empty action list."
                else:
                    try:
                        actions = [
                            parse_action(a) if isinstance(a, dict) else a
                            for a in raw_actions
                        ]
                    except (ValidationError, ValueError, TypeError) as exc:
                        validation_error = f"Invalid action payload: {exc}"

                if validation_error is not None:
                    steps.append(
                        StepRecord(
                            subtask=subtask,
                            actions=[],
                            results=[],
                            verdict=Verdict.RETRY,
                            advice=validation_error,
                            change_ratio=0.0,
                        )
                    )
                    retries += 1
                    if retries > self._limits.max_retries_per_subtask:
                        return RunReport(
                            state=LoopState.FAILED,
                            failure_reason=(
                                f"Max retries exceeded for subtask {subtask!r}: "
                                f"{validation_error}"
                            ),
                            total_steps=total_steps,
                            steps=steps,
                        )
                    advice = validation_error
                    continue

                results: list[ActionResult] = []
                for action in actions:
                    result = self._executor.execute(action)
                    results.append(result)
                    if not result.success:
                        break

                # 3. SETTLE & CAPTURE AFTER
                self._sleep(self._limits.settle_delay)
                after_img = self._adapter.capture_screen()
                ratio = change_ratio(before_img, after_img)
                after_obs = Observation(
                    screenshot=after_img,
                    step_index=total_steps,
                    change_ratio=ratio,
                )

                # 4. EVALUATING
                evaluation = self._evaluator.evaluate(subtask, before_obs, after_obs, results)
                steps.append(
                    StepRecord(
                        subtask=subtask,
                        actions=actions,
                        results=results,
                        verdict=evaluation.verdict,
                        advice=evaluation.advice,
                        change_ratio=ratio,
                    )
                )

                if evaluation.verdict == Verdict.SUCCESS:
                    subtask_idx += 1
                    retries = 0
                    advice = None
                elif evaluation.verdict == Verdict.RETRY:
                    retries += 1
                    if retries > self._limits.max_retries_per_subtask:
                        return RunReport(
                            state=LoopState.FAILED,
                            failure_reason=(
                                f"Max retries exceeded for subtask {subtask!r}."
                            ),
                            total_steps=total_steps,
                            steps=steps,
                        )
                    advice = evaluation.advice
                elif evaluation.verdict == Verdict.REPLAN:
                    replans += 1
                    if replans > self._limits.max_replans:
                        return RunReport(
                            state=LoopState.FAILED,
                            failure_reason="Maximum replans exceeded.",
                            total_steps=total_steps,
                            steps=steps,
                        )
                    advice = evaluation.advice
                    replan_requested = True
                    break

            if not replan_requested:
                return RunReport(
                    state=LoopState.FINISHED,
                    failure_reason=None,
                    total_steps=total_steps,
                    steps=steps,
                )
