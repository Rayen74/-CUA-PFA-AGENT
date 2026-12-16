"""Unit tests for cua.perception.vlm_observer."""

from __future__ import annotations

import json

import pytest
from PIL import Image

from cua.perception.image_processor import ImageProcessor
from cua.perception.vlm_observer import (
    BoundingBox,
    UIElement,
    VisualObservation,
    VLMObserver,
)
from cua.providers.base import ProviderInvalidResponseError, VLMRequest, VLMResponse


class FakeVLMProvider:
    """In-memory fake VLMProvider recording requests."""

    def __init__(self, response_text: str) -> None:
        self.response_text = response_text
        self.requests: list[VLMRequest] = []

    def generate(self, request: VLMRequest) -> VLMResponse:
        self.requests.append(request)
        return VLMResponse(text=self.response_text)


def test_vlm_observer_parses_and_maps_coordinates_to_original_screen() -> None:
    payload = json.dumps(
        {
            "description": "Windows File Explorer showing a folder",
            "elements": [
                {
                    "label": "Search box",
                    "role": "input",
                    "text": None,
                    "bbox": [0.5, 0.25, 1.0, 0.5],
                    "confidence": 0.96,
                }
            ],
        }
    )
    provider = FakeVLMProvider(payload)
    processor = ImageProcessor(max_width=960, max_height=540)
    observer = VLMObserver(
        provider=provider,
        image_processor=processor,
        prompt="inspect",
        temperature=0.15,
        max_tokens=400,
    )

    # Original 1920x1080 -> processed 960x540, but coordinates must map to 1920x1080
    screenshot = Image.new("RGB", (1920, 1080), color=(255, 255, 255))
    obs = observer.observe(screenshot)

    assert len(provider.requests) == 1
    assert provider.requests[0].prompt == "inspect"
    assert provider.requests[0].temperature == 0.15
    assert provider.requests[0].max_tokens == 400
    assert provider.requests[0].images[0].image.size == (960, 540)

    assert isinstance(obs, VisualObservation)
    assert obs.description == "Windows File Explorer showing a folder"
    assert obs.screen_size == (1920, 1080)
    assert len(obs.elements) == 1

    el = obs.elements[0]
    assert isinstance(el, UIElement)
    assert el.label == "Search box"
    assert el.role == "input"
    assert el.text is None
    assert el.confidence == 0.96
    assert el.bbox == BoundingBox(x1=960, y1=270, x2=1919, y2=540)
    assert el.center == (1439, 405)


@pytest.mark.parametrize(
    "bad_text",
    [
        "{not-json",
        json.dumps([]),
        json.dumps({"elements": []}),  # missing description
        json.dumps({"description": "ok"}),  # missing elements
        json.dumps({"description": "ok", "elements": [{"label": "x"}]}),  # missing role/bbox
        json.dumps(
            {
                "description": "ok",
                "elements": [{"label": "x", "role": "btn", "bbox": [-0.1, 0.0, 0.5, 0.5]}],
            }
        ),
        json.dumps(
            {
                "description": "ok",
                "elements": [{"label": "x", "role": "btn", "bbox": [0.8, 0.0, 0.2, 0.5]}],
            }
        ),
        json.dumps(
            {
                "description": "ok",
                "elements": [
                    {
                        "label": "x",
                        "role": "btn",
                        "bbox": [0.1, 0.1, 0.2, 0.2],
                        "confidence": 1.5,
                    }
                ],
            }
        ),
    ],
)
def test_vlm_observer_rejects_malformed_responses(bad_text: str) -> None:
    observer = VLMObserver(provider=FakeVLMProvider(bad_text))
    with pytest.raises(ProviderInvalidResponseError):
        observer.observe(Image.new("RGB", (800, 600)))
