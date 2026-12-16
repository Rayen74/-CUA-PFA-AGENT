"""Unit tests for provider-independent contracts in cua.providers.base."""

from __future__ import annotations

import pytest
from PIL import Image

from cua.providers.base import (
    ImageInput,
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    ProviderInvalidResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    VLMProvider,
    VLMRequest,
    VLMResponse,
)


class FakeLLMProvider:
    """In-memory fake satisfying ``LLMProvider``."""

    def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(text=f"echo: {request.prompt}", usage={"total_tokens": 5})


class FakeVLMProvider:
    """In-memory fake satisfying ``VLMProvider``."""

    def generate(self, request: VLMRequest) -> VLMResponse:
        return VLMResponse(
            text=f"saw {len(request.images)} image(s): {request.prompt}",
            usage={"total_tokens": 10},
        )


def test_fake_providers_satisfy_protocols() -> None:
    llm: LLMProvider = FakeLLMProvider()
    vlm: VLMProvider = FakeVLMProvider()
    assert isinstance(llm, LLMProvider)
    assert isinstance(vlm, VLMProvider)


def test_fake_llm_request_and_response() -> None:
    llm: LLMProvider = FakeLLMProvider()
    req = LLMRequest(prompt="plan task", system_prompt="be concise", temperature=0.2)
    resp = llm.generate(req)
    assert resp.text == "echo: plan task"
    assert resp.usage == {"total_tokens": 5}


def test_fake_vlm_request_and_response() -> None:
    vlm: VLMProvider = FakeVLMProvider()
    img = Image.new("RGB", (10, 10), color=(255, 0, 0))
    req = VLMRequest(prompt="describe screen", images=(ImageInput(image=img),))
    resp = vlm.generate(req)
    assert resp.text == "saw 1 image(s): describe screen"
    assert resp.usage == {"total_tokens": 10}


@pytest.mark.parametrize(
    "exc_cls",
    [
        ProviderTimeoutError,
        ProviderUnavailableError,
        ProviderInvalidResponseError,
    ],
)
def test_provider_exceptions_inherit_from_provider_error(exc_cls: type[ProviderError]) -> None:
    assert issubclass(exc_cls, ProviderError)
    with pytest.raises(ProviderError):
        raise exc_cls("boom")
