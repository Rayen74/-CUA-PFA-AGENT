"""Unit tests for cua.providers.vlm_provider."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any

import pytest
from PIL import Image

from cua.providers.base import (
    ImageInput,
    ProviderInvalidResponseError,
    VLMProvider,
    VLMRequest,
    VLMResponse,
)
from cua.providers.vlm_provider import OpenRouterVLMProvider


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


def test_vlm_provider_satisfies_protocol() -> None:
    provider = OpenRouterVLMProvider(FakeClient({}), model="m")  # type: ignore[arg-type]
    assert isinstance(provider, VLMProvider)


def test_vlm_provider_multimodal_multiple_images_and_jpeg_conversion() -> None:
    client = FakeClient(
        {
            "choices": [{"message": {"content": "clicked button"}}],
            "usage": {"total_tokens": 42},
        }
    )
    provider = OpenRouterVLMProvider(client, model="custom/vlm")  # type: ignore[arg-type]

    png_img = Image.new("RGB", (8, 8), color=(255, 0, 0))
    rgba_for_jpeg = Image.new("RGBA", (8, 8), color=(0, 255, 0, 128))

    resp = provider.generate(
        VLMRequest(
            prompt="find button",
            images=(
                ImageInput(image=png_img, mime_type="image/png"),
                ImageInput(image=rgba_for_jpeg, mime_type="image/jpeg"),
            ),
            system_prompt="vision system",
            temperature=0.1,
            max_tokens=300,
        )
    )

    assert resp == VLMResponse(text="clicked button", usage={"total_tokens": 42})
    call = client.calls[0]
    assert call["model"] == "custom/vlm"
    assert call["temperature"] == 0.1
    assert call["max_tokens"] == 300

    messages = call["messages"]
    assert messages[0] == {"role": "system", "content": "vision system"}
    user_content = messages[1]["content"]
    assert user_content[0] == {"type": "text", "text": "find button"}
    assert len(user_content) == 3

    png_url = user_content[1]["image_url"]["url"]
    assert png_url.startswith("data:image/png;base64,")
    png_bytes = base64.b64decode(png_url.split(",", 1)[1])
    assert Image.open(BytesIO(png_bytes)).format == "PNG"

    jpeg_url = user_content[2]["image_url"]["url"]
    assert jpeg_url.startswith("data:image/jpeg;base64,")
    jpeg_bytes = base64.b64decode(jpeg_url.split(",", 1)[1])
    assert Image.open(BytesIO(jpeg_bytes)).format == "JPEG"


def test_vlm_provider_invalid_mime_type_raises() -> None:
    client = FakeClient({"choices": [{"message": {"content": "ok"}}]})
    provider = OpenRouterVLMProvider(client, model="m")  # type: ignore[arg-type]
    img = Image.new("RGB", (4, 4))
    with pytest.raises(ProviderInvalidResponseError, match="Unsupported image MIME type"):
        provider.generate(
            VLMRequest(prompt="hi", images=(ImageInput(image=img, mime_type="image/bmp"),))
        )


def test_vlm_provider_invalid_response_raises() -> None:
    client = FakeClient({"choices": []})
    provider = OpenRouterVLMProvider(client, model="m")  # type: ignore[arg-type]
    img = Image.new("RGB", (4, 4))
    with pytest.raises(ProviderInvalidResponseError):
        provider.generate(VLMRequest(prompt="hi", images=(ImageInput(image=img),)))
