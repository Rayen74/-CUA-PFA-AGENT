"""Provider implementation for Vision-Language Models (VLMs) accepting image inputs."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

from PIL import Image

from cua.providers.base import (
    ImageInput,
    ProviderInvalidResponseError,
    VLMRequest,
    VLMResponse,
)
from cua.providers.openrouter_client import OpenRouterClient
from cua.providers.response_utils import extract_text_and_usage

_MIME_TO_FORMAT = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/jpg": "JPEG",
    "image/webp": "WEBP",
}


def _encode_image_to_data_url(image_input: ImageInput) -> str:
    """Encode an ``ImageInput`` in memory to a base64 data URL."""
    mime_type = image_input.mime_type.lower().strip()
    fmt = _MIME_TO_FORMAT.get(mime_type)
    if fmt is None:
        raise ProviderInvalidResponseError(f"Unsupported image MIME type: {image_input.mime_type!r}")

    img = image_input.image
    if not isinstance(img, Image.Image):
        raise ProviderInvalidResponseError("ImageInput.image must be a PIL.Image.Image.")

    if fmt == "JPEG" and img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGB")

    buf = BytesIO()
    try:
        img.save(buf, format=fmt)
    except Exception as exc:
        raise ProviderInvalidResponseError(f"Failed to encode image as {fmt}: {exc}") from exc

    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


class OpenRouterVLMProvider:
    """``VLMProvider`` implementation backed by ``OpenRouterClient``."""

    def __init__(self, client: OpenRouterClient, model: str) -> None:
        if not model or not model.strip():
            raise ValueError("model must be a non-empty string.")
        self._client = client
        self._model = model

    def generate(self, request: VLMRequest) -> VLMResponse:
        """Generate a multimodal response for ``request`` via OpenRouter."""
        messages: list[dict[str, Any]] = []
        if request.system_prompt is not None:
            messages.append({"role": "system", "content": request.system_prompt})

        user_content: list[dict[str, Any]] = [{"type": "text", "text": request.prompt}]
        for image_input in request.images:
            data_url = _encode_image_to_data_url(image_input)
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": data_url},
                }
            )
        messages.append({"role": "user", "content": user_content})

        data = self._client.create_chat_completion(
            model=self._model,
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        text, usage = extract_text_and_usage(data)
        return VLMResponse(text=text, usage=usage)
