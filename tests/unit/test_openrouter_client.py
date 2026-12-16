"""Unit tests for cua.providers.openrouter_client."""

from __future__ import annotations

import json

import httpx
import pytest

from cua.providers.base import (
    ProviderError,
    ProviderInvalidResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from cua.providers.openrouter_client import (
    OpenRouterAuthenticationError,
    OpenRouterClient,
    OpenRouterInvalidRequestError,
    OpenRouterRateLimitError,
)


def test_create_chat_completion_success() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    transport = httpx.MockTransport(handler)
    with OpenRouterClient(
        api_key="test-key",
        base_url="https://openrouter.ai",
        transport=transport,
    ) as client:
        data = client.create_chat_completion(
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.2,
            max_tokens=256,
        )

    assert data == {"choices": [{"message": {"content": "ok"}}]}
    assert captured["method"] == "POST"
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert captured["body"] == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.2,
        "max_tokens": 256,
    }


def test_timeout_raises_provider_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    client = OpenRouterClient(api_key="k", transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderTimeoutError):
        client.create_chat_completion(model="m", messages=[])
    client.close()


def test_network_error_raises_provider_unavailable_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection failed", request=request)

    client = OpenRouterClient(api_key="k", transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderUnavailableError):
        client.create_chat_completion(model="m", messages=[])
    client.close()


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (401, OpenRouterAuthenticationError),
        (403, OpenRouterAuthenticationError),
        (400, OpenRouterInvalidRequestError),
        (404, OpenRouterInvalidRequestError),
        (422, OpenRouterInvalidRequestError),
        (429, OpenRouterRateLimitError),
        (500, ProviderUnavailableError),
        (503, ProviderUnavailableError),
    ],
)
def test_http_error_classification_and_no_raw_body_leak(
    status_code: int, expected_exc: type[ProviderError]
) -> None:
    secret_body = "SENSITIVE_RAW_BODY_TOKEN"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text=secret_body)

    client = OpenRouterClient(api_key="k", transport=httpx.MockTransport(handler))
    with pytest.raises(expected_exc) as exc_info:
        client.create_chat_completion(model="m", messages=[])
    assert isinstance(exc_info.value, ProviderError)
    assert secret_body not in str(exc_info.value)
    client.close()


def test_malformed_json_raises_provider_invalid_response_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-json")

    client = OpenRouterClient(api_key="k", transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderInvalidResponseError, match="malformed JSON"):
        client.create_chat_completion(model="m", messages=[])
    client.close()


def test_client_close_prevents_further_requests() -> None:
    transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={}))
    client = OpenRouterClient(api_key="k", transport=transport)
    client.close()
    with pytest.raises(RuntimeError):
        client.create_chat_completion(model="m", messages=[])
