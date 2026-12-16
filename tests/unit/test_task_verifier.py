"""Unit tests for cua.verification.task_verifier."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from cua.core.action_schema import ClickAction
from cua.core.loop_types import ActionResult, Evaluation, Observation, Verdict
from cua.providers.base import ProviderInvalidResponseError, VLMRequest, VLMResponse
from cua.verification.task_verifier import VisualTaskEvaluator


class FakeVLMProvider:
    """In-memory fake VLMProvider."""

    def __init__(self, response_text: str = "") -> None:
        self.response_text = response_text
        self.requests: list[VLMRequest] = []

    def generate(self, request: VLMRequest) -> VLMResponse:
        self.requests.append(request)
        return VLMResponse(text=self.response_text)


def _obs(color: tuple[int, int, int], step: int) -> Observation:
    return Observation(screenshot=Image.new("RGB", (100, 100), color=color), step_index=step)


def test_evaluator_returns_retry_immediately_when_action_failed() -> None:
    vlm = FakeVLMProvider(json.dumps({"verdict": "success", "advice": None}))
    evaluator = VisualTaskEvaluator(provider=vlm)
    action = ClickAction(x=10, y=10)
    evaluation = evaluator.evaluate(
        "Click Save",
        _obs((0, 0, 0), 1),
        _obs((255, 255, 255), 1),
        [ActionResult(action=action, success=False, error="Out of bounds")],
    )
    assert evaluation == Evaluation(verdict=Verdict.RETRY, advice="Out of bounds")
    assert vlm.requests == []


@pytest.mark.parametrize(
    ("raw_verdict", "expected_verdict", "advice"),
    [
        ("success", Verdict.SUCCESS, None),
        ("retry", Verdict.RETRY, "Button not clicked"),
        ("replan", Verdict.REPLAN, "Folder not found"),
    ],
)
def test_evaluator_parses_valid_verdicts(
    raw_verdict: str, expected_verdict: Verdict, advice: str | None
) -> None:
    vlm = FakeVLMProvider(json.dumps({"verdict": raw_verdict, "advice": advice}))
    evaluator = VisualTaskEvaluator(provider=vlm, temperature=0.2, max_tokens=333)
    action = ClickAction(x=10, y=10)
    evaluation = evaluator.evaluate(
        "Open folder",
        _obs((0, 0, 0), 1),
        _obs((10, 10, 10), 1),
        [ActionResult(action=action, success=True)],
    )
    assert evaluation == Evaluation(verdict=expected_verdict, advice=advice)
    assert len(vlm.requests) == 1
    assert len(vlm.requests[0].images) == 2
    assert vlm.requests[0].temperature == 0.2
    assert vlm.requests[0].max_tokens == 333


@pytest.mark.parametrize(
    "bad_text",
    [
        "{not-json",
        json.dumps([]),
        json.dumps({"verdict": "invalid_verdict"}),
        json.dumps({"verdict": 123}),
    ],
)
def test_evaluator_rejects_malformed_vlm_responses(bad_text: str) -> None:
    evaluator = VisualTaskEvaluator(provider=FakeVLMProvider(bad_text))
    action = ClickAction(x=10, y=10)
    with pytest.raises(ProviderInvalidResponseError):
        evaluator.evaluate(
            "Open folder",
            _obs((0, 0, 0), 1),
            _obs((10, 10, 10), 1),
            [ActionResult(action=action, success=True)],
        )
