"""Provider-independent contracts, request/response types, and exceptions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from PIL import Image


class ProviderError(RuntimeError):
    """Base exception for all model provider errors."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider request times out."""


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is unreachable or unavailable."""


class ProviderInvalidResponseError(ProviderError):
    """Raised when a provider returns a malformed or invalid response."""


@dataclass(frozen=True)
class ImageInput:
    """Standardized image input for Vision-Language Model requests."""

    image: Image.Image
    mime_type: str = "image/png"


@dataclass(frozen=True)
class LLMRequest:
    """Standardized text-only request for an ``LLMProvider``."""

    prompt: str
    system_prompt: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024


@dataclass(frozen=True)
class LLMResponse:
    """Standardized response from an ``LLMProvider``."""

    text: str
    usage: dict[str, int] | None = None


@dataclass(frozen=True)
class VLMRequest:
    """Standardized multimodal request for a ``VLMProvider``."""

    prompt: str
    images: tuple[ImageInput, ...]
    system_prompt: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024


@dataclass(frozen=True)
class VLMResponse:
    """Standardized response from a ``VLMProvider``."""

    text: str
    usage: dict[str, int] | None = None


@runtime_checkable
class LLMProvider(Protocol):
    """Provider-independent interface for text-based Large Language Models."""

    def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a text response for ``request``."""


@runtime_checkable
class VLMProvider(Protocol):
    """Provider-independent interface for Vision-Language Models."""

    def generate(self, request: VLMRequest) -> VLMResponse:
        """Generate a response for ``request`` containing text and images."""
