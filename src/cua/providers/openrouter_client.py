"""HTTP client wrapper for interacting with the OpenRouter API."""

from __future__ import annotations

from types import TracebackType
from typing import Any, NoReturn, Self

import httpx

from cua.providers.base import (
    ProviderError,
    ProviderInvalidResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)


class OpenRouterAuthenticationError(ProviderError):
    """Raised on OpenRouter authentication/authorization failures (HTTP 401/403)."""


class OpenRouterInvalidRequestError(ProviderError):
    """Raised on invalid OpenRouter requests (HTTP 400/404/422)."""


class OpenRouterRateLimitError(ProviderError):
    """Raised when OpenRouter rate limits are exceeded (HTTP 429)."""


def _raise_for_http_status(exc: httpx.HTTPStatusError) -> NoReturn:
    status = exc.response.status_code
    if status in (401, 403):
        raise OpenRouterAuthenticationError(
            f"OpenRouter authentication failed (HTTP {status})."
        ) from exc
    if status in (400, 404, 422):
        raise OpenRouterInvalidRequestError(
            f"OpenRouter invalid request (HTTP {status})."
        ) from exc
    if status == 429:
        raise OpenRouterRateLimitError("OpenRouter rate limit exceeded (HTTP 429).") from exc
    raise ProviderUnavailableError(f"OpenRouter HTTP error {status}.") from exc


class OpenRouterClient:
    """Synchronous HTTPX client for OpenRouter chat completions."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai",
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("api_key must be a non-empty string.")
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            transport=transport,
        )

    def create_chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Send a chat completion request and return the parsed JSON dictionary."""
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            response = self._client.post("/api/v1/chat/completions", json=payload)
            response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError(f"OpenRouter request timed out: {exc}") from exc
        except httpx.HTTPStatusError as exc:
            _raise_for_http_status(exc)
        except httpx.RequestError as exc:
            raise ProviderUnavailableError(f"OpenRouter network error: {exc}") from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderInvalidResponseError(
                f"OpenRouter returned malformed JSON: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ProviderInvalidResponseError(
                f"Expected JSON object from OpenRouter, got {type(data).__name__}."
            )
        return data

    def close(self) -> None:
        """Close the underlying HTTPX client."""
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
