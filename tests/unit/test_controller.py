"""Unit tests for cua.reasoning.controller."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from cua.core.action_schema import TypeTextAction
from cua.core.loop_types import (
    ActionResult,
    ActorContext,
    HistoryEntry,
    Observation,
    Verdict,
)
from cua.perception.vlm_observer import VLMObserver
from cua.providers.base import (
    LLMRequest,
    LLMResponse,
    ProviderInvalidResponseError,
    ProviderUnavailableError,
    VLMRequest,
    VLMResponse,
)
from cua.reasoning.controller import VisualActionController


class FakeVLMProvider:
    """In-memory fake VLMProvider."""

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.requests: list[VLMRequest] = []

    def generate(self, request: VLMRequest) -> VLMResponse:
        self.requests.append(request)
        return VLMResponse(text=self.response_text)


class FakeLLMProvider:
    """In-memory fake LLMProvider."""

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


def _make_observer() -> VLMObserver:
    vlm_payload = json.dumps(
        {
            "description": "Desktop with Save button",
            "elements": [
                {
                    "label": "Save",
                    "role": "button",
                    "text": "Save",
                    "bbox": [0.4, 0.4, 0.6, 0.6],
                    "confidence": 0.95,
                }
            ],
        }
    )
    return VLMObserver(provider=FakeVLMProvider(vlm_payload))


def test_controller_integrates_observer_history_and_returns_raw_actions() -> None:
    llm_payload = json.dumps(
        {
            "actions": [
                {"type": "click", "x": 500, "y": 500},
            ]
        }
    )
    llm = FakeLLMProvider(llm_payload)
    controller = VisualActionController(
        llm_provider=llm,
        observer=_make_observer(),
        temperature=0.25,
        max_tokens=512,
    )

    secret = "TopSecretPassword!"
    prior_action = TypeTextAction(text=secret)
    history = (
        HistoryEntry(
            step_index=1,
            subtask="Enter password",
            actions=(prior_action,),
            results=(ActionResult(action=prior_action, success=True),),
            verdict=Verdict.SUCCESS,
        ),
    )
    obs = Observation(screenshot=Image.new("RGB", (1000, 1000)), step_index=2)
    ctx = ActorContext(observation=obs, history=history)

    actions = controller.act("Click Save", ctx, advice="Try center")

    assert actions == [{"type": "click", "x": 500, "y": 500}]
    assert len(llm.requests) == 1
    assert llm.requests[0].temperature == 0.25
    assert llm.requests[0].max_tokens == 512
    sent_payload = json.loads(llm.requests[0].prompt)
    assert sent_payload["subtask"] == "Click Save"
    assert sent_payload["advice"] == "Try center"
    assert sent_payload["observation"]["description"] == "Desktop with Save button"
    assert sent_payload["observation"]["elements"][0]["center"] == [500, 500]
    assert secret not in llm.requests[0].prompt


@pytest.mark.parametrize(
    "bad_text",
    [
        "{not-json",
        json.dumps([]),
        json.dumps({}),
        json.dumps({"actions": []}),
        json.dumps({"actions": ["click"]}),
        json.dumps({"actions": [{"type": "unsupported_action"}]}),
    ],
)
def test_controller_rejects_malformed_or_unsupported_actions(bad_text: str) -> None:
    controller = VisualActionController(
        llm_provider=FakeLLMProvider(bad_text),
        observer=_make_observer(),
    )
    obs = Observation(screenshot=Image.new("RGB", (800, 600)), step_index=1)
    with pytest.raises(ProviderInvalidResponseError):
        controller.act("Click Save", ActorContext(observation=obs), advice=None)


def test_controller_propagates_provider_error() -> None:
    controller = VisualActionController(
        llm_provider=FakeLLMProvider(error=ProviderUnavailableError("down")),
        observer=_make_observer(),
    )
    obs = Observation(screenshot=Image.new("RGB", (800, 600)), step_index=1)
    with pytest.raises(ProviderUnavailableError):
        controller.act("Click Save", ActorContext(observation=obs), advice=None)
