"""Shared response parsing utilities for OpenRouter providers."""

from __future__ import annotations

from typing import Any

from cua.providers.base import ProviderInvalidResponseError


def extract_text_and_usage(data: dict[str, Any]) -> tuple[str, dict[str, int] | None]:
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
