"""Unit tests for cua.reasoning.planner."""

from __future__ import annotations

import json

import pytest

from cua.providers.base import (
    LLMRequest,
    LLMResponse,
    ProviderInvalidResponseError,
    ProviderTimeoutError,
)
from cua.reasoning.planner import LLMPlanner


class FakeLLMProvider:
    """In-memory fake LLMProvider recording requests."""

    def __init__(
        self,
        response_text: str = "",
        error: BaseException | None = None,
    ) -> None:
        self.response_text = response_text
        self.error = error
        self.requests: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return LLMResponse(text=self.response_text)


def test_planner_builds_request_and_parses_subtasks() -> None:
    payload = json.dumps({"subtasks": ["Open app", "Click button"]})
    llm = FakeLLMProvider(payload)
    planner = LLMPlanner(provider=llm, temperature=0.35, max_tokens=777)

    subtasks = planner.plan("Complete form", advice="Previous button was disabled")

    assert subtasks == ["Open app", "Click button"]
    assert len(llm.requests) == 1
    req = llm.requests[0]
    assert "Complete form" in req.prompt
    assert "Previous button was disabled" in req.prompt
    assert req.system_prompt is not None
    assert req.temperature == 0.35
    assert req.max_tokens == 777


@pytest.mark.parametrize(
    "bad_text",
    [
        "{not-json",
        json.dumps([]),
        json.dumps({}),
        json.dumps({"subtasks": []}),
        json.dumps({"subtasks": ["ok", "   "]}),
        json.dumps({"subtasks": [123]}),
    ],
)
def test_planner_rejects_empty_and_malformed_plans(bad_text: str) -> None:
    planner = LLMPlanner(provider=FakeLLMProvider(bad_text))
    with pytest.raises(ProviderInvalidResponseError):
        planner.plan("Do something", advice=None)


def test_planner_propagates_provider_error() -> None:
    planner = LLMPlanner(provider=FakeLLMProvider(error=ProviderTimeoutError("timeout")))
    with pytest.raises(ProviderTimeoutError):
        planner.plan("Do something", advice=None)
