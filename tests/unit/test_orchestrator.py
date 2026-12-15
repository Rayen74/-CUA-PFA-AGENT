"""Unit tests for cua.orchestrator and cua.reasoning.scripted."""

from __future__ import annotations

import pytest
from PIL import Image

from cua.core.action_schema import ClickAction
from cua.core.loop_types import (
    ActionResult,
    ActorContext,
    Evaluation,
    HistoryEntry,
    Observation,
    RawAction,
    Verdict,
)
from cua.orchestrator import Limits, LoopState, Orchestrator
from cua.platforms.base import (
    DesktopAdapter,
    DesktopAdapterError,
    EmergencyStopError,
    ScreenSize,
    ScrollDirection,
)
from cua.reasoning.scripted import (
    ScreenDiffEvaluator,
    ScriptedActor,
    ScriptedPlanner,
)


def _img(color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", (20, 20), color=color)


def _noop_sleep(_seconds: float) -> None:
    return None


class FakeAdapter(DesktopAdapter):
    """In-memory DesktopAdapter returning scripted screenshots and recording calls."""

    def __init__(
        self,
        screenshots: list[Image.Image],
        error_on_click: BaseException | None = None,
    ) -> None:
        self._screenshots = list(screenshots)
        self._error_on_click = error_on_click
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def capture_screen(self) -> Image.Image:
        if len(self._screenshots) > 1:
            return self._screenshots.pop(0)
        return self._screenshots[0]

    def get_screen_size(self) -> ScreenSize:
        return (1920, 1080)

    def click(self, x: int, y: int) -> None:
        self.calls.append(("click", (x, y)))
        if self._error_on_click is not None:
            raise self._error_on_click

    def double_click(self, x: int, y: int) -> None:
        self.calls.append(("double_click", (x, y)))

    def right_click(self, x: int, y: int) -> None:
        self.calls.append(("right_click", (x, y)))

    def drag_and_drop(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.calls.append(("drag_and_drop", (x1, y1, x2, y2)))

    def move_mouse(self, x: int, y: int) -> None:
        self.calls.append(("move_mouse", (x, y)))

    def type_text(self, text: str) -> None:
        self.calls.append(("type_text", (text,)))

    def press_key(self, key: str) -> None:
        self.calls.append(("press_key", (key,)))

    def hotkey(self, *keys: str) -> None:
        self.calls.append(("hotkey", keys))

    def scroll(self, x: int, y: int, direction: ScrollDirection, amount: int) -> None:
        self.calls.append(("scroll", (x, y, direction, amount)))


def test_nominal_two_subtasks_finished() -> None:
    adapter = FakeAdapter(
        [_img((0, 0, 0)), _img((10, 10, 10)), _img((10, 10, 10)), _img((20, 20, 20))]
    )
    planner = ScriptedPlanner(["step1", "step2"])
    actor = ScriptedActor(
        {
            "step1": [ClickAction(x=10, y=10)],
            "step2": [ClickAction(x=20, y=20)],
        }
    )
    orch = Orchestrator(
        adapter, planner, actor, ScreenDiffEvaluator(), sleep=_noop_sleep
    )
    report = orch.run("do task")
    assert report.state == LoopState.FINISHED
    assert report.failure_reason is None
    assert report.total_steps == 2
    assert len(report.steps) == 2
    assert all(s.verdict == Verdict.SUCCESS for s in report.steps)


def test_unchanged_screen_retries_then_succeeds_and_clears_advice() -> None:
    # Step 1: same -> RETRY; Step 2: diff -> SUCCESS; Step 3 (step2): diff -> SUCCESS
    adapter = FakeAdapter(
        [
            _img((0, 0, 0)),
            _img((0, 0, 0)),
            _img((0, 0, 0)),
            _img((50, 50, 50)),
            _img((50, 50, 50)),
            _img((100, 100, 100)),
        ]
    )
    received_advices: list[tuple[str, str | None]] = []

    class RecordingActor(ScriptedActor):
        def act(
            self,
            subtask: str,
            context: ActorContext,
            advice: str | None,
        ) -> list[RawAction]:
            received_advices.append((subtask, advice))
            return super().act(subtask, context, advice)

    actor = RecordingActor(
        {
            "step1": [ClickAction(x=10, y=10)],
            "step2": [ClickAction(x=20, y=20)],
        }
    )
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["step1", "step2"]),
        actor,
        ScreenDiffEvaluator(),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FINISHED
    assert report.total_steps == 3
    assert received_advices == [
        ("step1", None),
        ("step1", "L'écran n'a pas changé après l'action."),
        ("step2", None),
    ]
    assert actor.last_advice == "L'écran n'a pas changé après l'action."


def test_exceeding_max_retries_fails() -> None:
    adapter = FakeAdapter([_img((0, 0, 0))])  # always identical
    actor = ScriptedActor({"step1": [ClickAction(x=10, y=10)]})
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["step1"]),
        actor,
        ScreenDiffEvaluator(),
        limits=Limits(max_retries_per_subtask=1, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FAILED
    assert report.total_steps == 2


def test_replan_then_fail_when_max_replans_exceeded() -> None:
    class ReplanEvaluator:
        def evaluate(
            self,
            subtask: str,
            before: Observation,
            after: Observation,
            results: list[ActionResult],
        ) -> Evaluation:
            return Evaluation(verdict=Verdict.REPLAN, advice="try another plan")

    plan_calls: list[str | None] = []

    class RecordingPlanner:
        def plan(self, task: str, advice: str | None) -> list[str]:
            plan_calls.append(advice)
            return ["step1"]

    adapter = FakeAdapter([_img((0, 0, 0)), _img((10, 10, 10))])
    actor = ScriptedActor({"step1": [ClickAction(x=10, y=10)]})
    orch = Orchestrator(
        adapter,
        RecordingPlanner(),
        actor,
        ReplanEvaluator(),
        limits=Limits(max_replans=1, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FAILED
    assert plan_calls == [None, "try another plan"]
    assert report.total_steps == 2


def test_max_total_steps_reached_fails() -> None:
    adapter = FakeAdapter([_img((0, 0, 0)), _img((10, 10, 10)), _img((20, 20, 20))])
    actor = ScriptedActor(
        {"s1": [ClickAction(x=10, y=10)], "s2": [ClickAction(x=20, y=20)]}
    )
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1", "s2"]),
        actor,
        ScreenDiffEvaluator(),
        limits=Limits(max_total_steps=1, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FAILED
    assert report.total_steps == 1


def test_empty_plan_fails_immediately() -> None:
    adapter = FakeAdapter([_img((0, 0, 0))])
    orch = Orchestrator(
        adapter,
        ScriptedPlanner([]),
        ScriptedActor({}),
        ScreenDiffEvaluator(),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FAILED
    assert report.total_steps == 0


def test_action_failure_stops_remaining_actions() -> None:
    adapter = FakeAdapter(
        [_img((0, 0, 0)), _img((10, 10, 10))],
        error_on_click=DesktopAdapterError("boom"),
    )
    actor = ScriptedActor(
        {"s1": [ClickAction(x=10, y=10), ClickAction(x=20, y=20)]}
    )
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1"]),
        actor,
        ScreenDiffEvaluator(),
        limits=Limits(max_retries_per_subtask=0, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FAILED
    assert len(adapter.calls) == 1
    assert report.steps[0].results[0].error == "boom"


def test_emergency_stop_propagates_out_of_run() -> None:
    adapter = FakeAdapter(
        [_img((0, 0, 0))],
        error_on_click=EmergencyStopError("corner"),
    )
    actor = ScriptedActor({"s1": [ClickAction(x=10, y=10)]})
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1"]),
        actor,
        ScreenDiffEvaluator(),
        sleep=_noop_sleep,
    )
    with pytest.raises(EmergencyStopError, match="corner"):
        orch.run("task")


def test_change_ratio_computed_once_per_step(monkeypatch: pytest.MonkeyPatch) -> None:
    import cua.orchestrator as orch_mod
    import cua.verification.screen_diff as diff_mod

    call_count = 0
    real_change_ratio = diff_mod.change_ratio

    def counting_change_ratio(before: Image.Image, after: Image.Image) -> float:
        nonlocal call_count
        call_count += 1
        return real_change_ratio(before, after)

    monkeypatch.setattr(orch_mod, "change_ratio", counting_change_ratio)
    monkeypatch.setattr(diff_mod, "change_ratio", counting_change_ratio)

    adapter = FakeAdapter(
        [_img((0, 0, 0)), _img((10, 10, 10)), _img((10, 10, 10)), _img((20, 20, 20))]
    )
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1", "s2"]),
        ScriptedActor({"s1": [ClickAction(x=10, y=10)], "s2": [ClickAction(x=20, y=20)]}),
        ScreenDiffEvaluator(),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FINISHED
    assert report.total_steps == 2
    assert call_count == 2


def test_empty_action_list_is_not_success() -> None:
    class EmptyActor:
        def act(
            self, subtask: str, context: ActorContext, advice: str | None
        ) -> list[RawAction]:
            return []

    adapter = FakeAdapter([_img((0, 0, 0)), _img((10, 10, 10))])
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1"]),
        EmptyActor(),
        ScreenDiffEvaluator(),
        limits=Limits(max_retries_per_subtask=1, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FAILED
    assert report.total_steps == 2
    assert all(s.verdict == Verdict.RETRY for s in report.steps)
    assert adapter.calls == []


def test_scripted_actor_unknown_subtask_raises() -> None:
    actor = ScriptedActor({"known": [ClickAction(x=10, y=10)]})
    obs = Observation(screenshot=_img((0, 0, 0)), step_index=1)
    with pytest.raises(ValueError, match="Unknown subtask"):
        actor.act("unknown", ActorContext(observation=obs), None)


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"type": "click", "x": 10, "y": 20, "extra": 1},
        {"type": "click", "x": 10},  # missing y
        {"type": "unknown_action", "x": 10, "y": 20},
    ],
)
def test_invalid_action_payload_executes_nothing_and_retries_to_fail(
    bad_payload: dict[str, object],
) -> None:
    class MixedActor:
        def act(
            self, subtask: str, context: ActorContext, advice: str | None
        ) -> list[RawAction]:
            # First action is valid, second is invalid: neither must execute.
            return [ClickAction(x=10, y=10), bad_payload]  # type: ignore[list-item]

    adapter = FakeAdapter([_img((0, 0, 0)), _img((10, 10, 10))])
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1"]),
        MixedActor(),
        ScreenDiffEvaluator(),
        limits=Limits(max_retries_per_subtask=0, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FAILED
    assert adapter.calls == []
    assert report.steps[0].verdict == Verdict.RETRY
    assert "Invalid action payload" in (report.steps[0].advice or "")


def test_actor_receives_execution_history_across_steps() -> None:
    contexts: list[ActorContext] = []

    class HistoryInspectingActor:
        def act(
            self, subtask: str, context: ActorContext, advice: str | None
        ) -> list[RawAction]:
            contexts.append(context)
            return [ClickAction(x=10, y=10)]

    adapter = FakeAdapter(
        [_img((0, 0, 0)), _img((10, 10, 10)), _img((10, 10, 10)), _img((20, 20, 20))]
    )
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1", "s2"]),
        HistoryInspectingActor(),
        ScreenDiffEvaluator(),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FINISHED
    assert len(contexts) == 2
    assert contexts[0].history == ()
    assert len(contexts[1].history) == 1
    entry = contexts[1].history[0]
    assert isinstance(entry, HistoryEntry)
    assert entry.subtask == "s1"
    assert entry.verdict == Verdict.SUCCESS


def test_state_transitions_for_success_failure_and_replan() -> None:
    # 1. Success
    adapter_ok = FakeAdapter([_img((0, 0, 0)), _img((10, 10, 10))])
    report_ok = Orchestrator(
        adapter_ok,
        ScriptedPlanner(["s1"]),
        ScriptedActor({"s1": [ClickAction(x=10, y=10)]}),
        ScreenDiffEvaluator(),
        sleep=_noop_sleep,
    ).run("task")
    assert report_ok.transitions == (
        LoopState.PLANNING,
        LoopState.ACTING,
        LoopState.EVALUATING,
        LoopState.FINISHED,
    )

    # 2. Failure (empty plan)
    report_fail = Orchestrator(
        FakeAdapter([_img((0, 0, 0))]),
        ScriptedPlanner([]),
        ScriptedActor({}),
        ScreenDiffEvaluator(),
        sleep=_noop_sleep,
    ).run("task")
    assert report_fail.transitions == (LoopState.PLANNING, LoopState.FAILED)

    # 3. Replan then fail
    class ReplanEval:
        def evaluate(
            self,
            subtask: str,
            before: Observation,
            after: Observation,
            results: list[ActionResult],
        ) -> Evaluation:
            return Evaluation(verdict=Verdict.REPLAN, advice="replan")

    report_replan = Orchestrator(
        FakeAdapter([_img((0, 0, 0)), _img((10, 10, 10))]),
        ScriptedPlanner(["s1"]),
        ScriptedActor({"s1": [ClickAction(x=10, y=10)]}),
        ReplanEval(),
        limits=Limits(max_replans=1, settle_delay=0.0),
        sleep=_noop_sleep,
    ).run("task")
    assert report_replan.transitions == (
        LoopState.PLANNING,
        LoopState.ACTING,
        LoopState.EVALUATING,
        LoopState.PLANNING,
        LoopState.ACTING,
        LoopState.EVALUATING,
        LoopState.FAILED,
    )


def test_replay_on_retry_false_does_not_blindly_replay() -> None:
    act_calls = 0

    class AdaptiveActor:
        def act(
            self, subtask: str, context: ActorContext, advice: str | None
        ) -> list[RawAction]:
            nonlocal act_calls
            act_calls += 1
            if not context.history:
                return [ClickAction(x=10, y=10)]
            # On retry with history, choose a different action instead of replaying
            return [ClickAction(x=99, y=99)]

    adapter = FakeAdapter(
        [_img((0, 0, 0)), _img((0, 0, 0)), _img((0, 0, 0)), _img((50, 50, 50))]
    )
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1"]),
        AdaptiveActor(),
        ScreenDiffEvaluator(),
        limits=Limits(replay_on_retry=False, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FINISHED
    assert act_calls == 2
    assert adapter.calls == [("click", (10, 10)), ("click", (99, 99))]


def test_replay_on_retry_true_replays_without_calling_actor() -> None:
    act_calls = 0

    class CountingActor:
        def act(
            self, subtask: str, context: ActorContext, advice: str | None
        ) -> list[RawAction]:
            nonlocal act_calls
            act_calls += 1
            return [ClickAction(x=10, y=10)]

    adapter = FakeAdapter(
        [_img((0, 0, 0)), _img((0, 0, 0)), _img((0, 0, 0)), _img((50, 50, 50))]
    )
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1"]),
        CountingActor(),
        ScreenDiffEvaluator(),
        limits=Limits(replay_on_retry=True, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FINISHED
    assert act_calls == 1
    assert adapter.calls == [("click", (10, 10)), ("click", (10, 10))]


@pytest.mark.parametrize(
    "bad_item",
    [
        "click(10, 10)",
        42,
        None,
        object(),
    ],
)
def test_non_action_objects_rejected_before_execution(bad_item: object) -> None:
    class BadObjectActor:
        def act(
            self, subtask: str, context: ActorContext, advice: str | None
        ) -> list[RawAction]:
            return [ClickAction(x=10, y=10), bad_item]  # type: ignore[list-item]

    adapter = FakeAdapter([_img((0, 0, 0)), _img((10, 10, 10))])
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1"]),
        BadObjectActor(),
        ScreenDiffEvaluator(),
        limits=Limits(max_retries_per_subtask=0, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FAILED
    assert adapter.calls == []


def test_negative_max_history_entries_raises() -> None:
    with pytest.raises(ValueError, match="max_history_entries"):
        Limits(max_history_entries=-1)


@pytest.mark.parametrize(
    ("limit", "expected_lengths"),
    [
        (0, [0, 0, 0]),
        (1, [0, 1, 1]),
        (10, [0, 1, 2]),
    ],
)
def test_bounded_history_limits(limit: int, expected_lengths: list[int]) -> None:
    seen_lengths: list[int] = []

    class HistoryLengthActor:
        def act(
            self, subtask: str, context: ActorContext, advice: str | None
        ) -> list[RawAction]:
            seen_lengths.append(len(context.history))
            return [ClickAction(x=10, y=10)]

    adapter = FakeAdapter(
        [
            _img((0, 0, 0)),
            _img((10, 10, 10)),
            _img((10, 10, 10)),
            _img((20, 20, 20)),
            _img((20, 20, 20)),
            _img((30, 30, 30)),
        ]
    )
    orch = Orchestrator(
        adapter,
        ScriptedPlanner(["s1", "s2", "s3"]),
        HistoryLengthActor(),
        ScreenDiffEvaluator(),
        limits=Limits(max_history_entries=limit, settle_delay=0.0),
        sleep=_noop_sleep,
    )
    report = orch.run("task")
    assert report.state == LoopState.FINISHED
    assert seen_lengths == expected_lengths


def test_serialize_history_for_model_redacts_text_without_mutating_internal() -> None:
    from cua.core.action_schema import HotkeyAction, PressKeyAction, TypeTextAction
    from cua.core.loop_types import HistoryRedactionPolicy, serialize_history_for_model

    secret_text = "SuperSecretPassword123!"
    secret_key = "enter"
    secret_hotkey = ["ctrl", "v"]
    secret_subtask = "login to secret-portal.internal"
    secret_advice = "retry with token=abc123"
    secret_error = "failed on /home/alice/secret.txt"

    a1 = TypeTextAction(text=secret_text)
    a2 = PressKeyAction(key=secret_key)
    a3 = HotkeyAction(keys=secret_hotkey)
    entry = HistoryEntry(
        step_index=1,
        subtask=secret_subtask,
        actions=(a1, a2, a3),
        results=(
            ActionResult(action=a1, success=True),
            ActionResult(action=a2, success=True),
            ActionResult(action=a3, success=False, error=secret_error),
        ),
        verdict=Verdict.RETRY,
        advice=secret_advice,
    )
    history = (entry,)

    # Default policy: privacy-preserving
    default_out = serialize_history_for_model(history)
    serialized_str = str(default_out)
    for sensitive in (
        secret_text,
        secret_key,
        "ctrl",
        secret_subtask,
        secret_advice,
        secret_error,
    ):
        assert sensitive not in serialized_str

    assert default_out[0]["step_index"] == 1
    assert default_out[0]["verdict"] == "retry"
    assert default_out[0]["subtask"] == "[REDACTED]"
    assert default_out[0]["advice"] == "[REDACTED]"
    assert default_out[0]["actions"][0] == {"type": "type_text", "text": "[REDACTED]"}
    assert default_out[0]["actions"][1] == {"type": "press_key", "key": "[REDACTED]"}
    assert default_out[0]["actions"][2] == {
        "type": "hotkey",
        "keys": ["[REDACTED]", "[REDACTED]"],
    }
    assert default_out[0]["results"][2] == {"success": False, "error": "[REDACTED]"}

    # Internal history remains intact
    assert isinstance(entry.actions[0], TypeTextAction)
    assert entry.actions[0].text == secret_text

    # Explicit allowlist policy + custom text_redactor
    allow_all = HistoryRedactionPolicy(
        include_subtask=True,
        include_advice=True,
        include_errors=True,
        include_key_names=True,
        include_text=True,
        text_redactor=lambda s: s.replace("abc123", "***"),
    )
    allowed_out = serialize_history_for_model(history, policy=allow_all)
    assert allowed_out[0]["actions"][0]["text"] == secret_text
    assert allowed_out[0]["actions"][1]["key"] == secret_key
    assert allowed_out[0]["advice"] == "retry with token=***"


def test_raw_dict_actions_accepted_and_unrelated_basemodel_rejected() -> None:
    from pydantic import BaseModel

    class DictActor:
        def act(
            self, subtask: str, context: ActorContext, advice: str | None
        ) -> list[RawAction]:
            return [{"type": "click", "x": 15, "y": 25}]

    adapter_ok = FakeAdapter([_img((0, 0, 0)), _img((10, 10, 10))])
    report_ok = Orchestrator(
        adapter_ok,
        ScriptedPlanner(["s1"]),
        DictActor(),
        ScreenDiffEvaluator(),
        sleep=_noop_sleep,
    ).run("task")
    assert report_ok.state == LoopState.FINISHED
    assert adapter_ok.calls == [("click", (15, 25))]

    class UnrelatedModel(BaseModel):
        type: str = "click"
        x: int = 10
        y: int = 20

    class UnrelatedActor:
        def act(
            self, subtask: str, context: ActorContext, advice: str | None
        ) -> list[RawAction]:
            return [ClickAction(x=10, y=10), UnrelatedModel()]  # type: ignore[list-item]

    adapter_bad = FakeAdapter([_img((0, 0, 0)), _img((10, 10, 10))])
    report_bad = Orchestrator(
        adapter_bad,
        ScriptedPlanner(["s1"]),
        UnrelatedActor(),
        ScreenDiffEvaluator(),
        limits=Limits(max_retries_per_subtask=0, settle_delay=0.0),
        sleep=_noop_sleep,
    ).run("task")
    assert report_bad.state == LoopState.FAILED
    assert adapter_bad.calls == []
