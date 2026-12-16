"""Provider implementation for text-based Large Language Models (LLMs)."""

from __future__ import annotations

from typing import Any

from cua.providers.base import (
    LLMRequest,
    LLMResponse,
    ProviderInvalidResponseError,
)
from cua.providers.openrouter_client import OpenRouterClient


def _extract_text_and_usage(data: dict[str, Any]) -> tuple[str, dict[str, int] | None]:
    """Extract assistant text and optional token usage from an OpenRouter response."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ProviderInvalidResponseError("Response missing non-empty 'choices' list.")

    first = choices[0]
    if not isinstance(first, dict):
        raise ProviderInvalidResponseError("First choice must be a JSON object.")

    message = first.get("message")
    if not isinstance(message, dict):
        raise ProviderInvalidResponseError("Choice missing 'message' object.")

    content = message.get("content")
    if not isinstance(content, str):
        raise ProviderInvalidResponseError("Message 'content' must be a string.")

    raw_usage = data.get("usage")
    usage: dict[str, int] | None = None
    if raw_usage is not None:
        if not isinstance(raw_usage, dict):
            raise ProviderInvalidResponseError("Response 'usage' must be a JSON object.")
        usage = {
            str(k): int(v)
            for k, v in raw_usage.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }

    return content, usage


class OpenRouterLLMProvider:
    """``LLMProvider`` implementation backed by ``OpenRouterClient``."""

    def __init__(self, client: OpenRouterClient, model: str) -> None:
        if not model or not model.strip():
            raise ValueError("model must be a non-empty string.")
        self._client = client
        self._model = model

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a text response for ``request`` via OpenRouter."""
        messages: list[dict[str, Any]] = []
        if request.system_prompt is not None:
            messages.append({"role": "system", "content": request.system_prompt})
        messages.append({"role": "user", "content": request.prompt})

        data = self._client.create_chat_completion(
            model=self._model,
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        text, usage = _extract_text_and_usage(data)
        return LLMResponse(text=text, usage=usage)
