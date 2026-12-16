"""Provider implementation for text-based Large Language Models (LLMs)."""

from __future__ import annotations

from typing import Any

from cua.providers.base import LLMRequest, LLMResponse
from cua.providers.openrouter_client import OpenRouterClient
from cua.providers.response_utils import extract_text_and_usage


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
        text, usage = extract_text_and_usage(data)
        return LLMResponse(text=text, usage=usage)
