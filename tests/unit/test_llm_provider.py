"""Unit tests for cua.providers.llm_provider."""

from __future__ import annotations

from typing import Any

import pytest

from cua.providers.base import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderInvalidResponseError,
)
from cua.providers.llm_provider import OpenRouterLLMProvider


class FakeClient:
    """In-memory fake OpenRouterClient."""

    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        return self.response


def test_llm_provider_satisfies_protocol() -> None:
    provider = OpenRouterLLMProvider(FakeClient({}), model="m")  # type: ignore[arg-type]
    assert isinstance(provider, LLMProvider)


def test_llm_provider_with_system_prompt_and_usage() -> None:
    client = FakeClient(
        {
            "choices": [{"message": {"content": "hello back"}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    )
    provider = OpenRouterLLMProvider(client, model="custom/llm")  # type: ignore[arg-type]
    resp = provider.generate(
        LLMRequest(
            prompt="hello",
            system_prompt="be helpful",
            temperature=0.3,
            max_tokens=512,
        )
    )

    assert resp == LLMResponse(
        text="hello back",
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )
    assert client.calls == [
        {
            "model": "custom/llm",
            "messages": [
                {"role": "system", "content": "be helpful"},
                {"role": "user", "content": "hello"},
            ],
            "temperature": 0.3,
            "max_tokens": 512,
        }
    ]


def test_llm_provider_omits_system_message_when_none() -> None:
    client = FakeClient({"choices": [{"message": {"content": "ok"}}]})
    provider = OpenRouterLLMProvider(client, model="m")  # type: ignore[arg-type]
    resp = provider.generate(LLMRequest(prompt="hi"))
    assert resp == LLMResponse(text="ok", usage=None)
    assert client.calls[0]["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "bad_response",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": 123}}]},
    ],
)
def test_llm_provider_invalid_response_raises(bad_response: dict[str, Any]) -> None:
    client = FakeClient(bad_response)
    provider = OpenRouterLLMProvider(client, model="m")  # type: ignore[arg-type]
    with pytest.raises(ProviderInvalidResponseError):
        provider.generate(LLMRequest(prompt="hi"))
