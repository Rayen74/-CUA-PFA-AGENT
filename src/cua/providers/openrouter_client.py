"""HTTP client wrapper for interacting with the OpenRouter API."""

from __future__ import annotations

from types import TracebackType
from typing import Any, Self

import httpx

from cua.providers.base import (
    ProviderInvalidResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)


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
            raise ProviderUnavailableError(
                f"OpenRouter HTTP error {exc.response.status_code}: {exc.response.text}"
            ) from exc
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
