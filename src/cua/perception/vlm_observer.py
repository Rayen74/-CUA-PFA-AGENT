"""Uses a VLMProvider to interpret screenshots into structured observations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from PIL import Image

from cua.perception.image_processor import ImageProcessor
from cua.providers.base import ProviderInvalidResponseError, VLMProvider, VLMRequest

_DEFAULT_OBSERVER_PROMPT = (
    "Analyze the screenshot and return a JSON object with 'description' (string) "
    "and 'elements' (list of objects with 'label', 'role', 'text', 'bbox' "
    "[x1, y1, x2, y2] normalized in [0, 1], and optional 'confidence' in [0, 1])."
)


@dataclass(frozen=True)
class BoundingBox:
    """Pixel bounding box in original screenshot coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> tuple[int, int]:
        """Return ``(cx, cy)`` center coordinates in original screenshot pixels."""
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)


@dataclass(frozen=True)
class UIElement:
    """A visible UI element detected by the VLM."""

    label: str
    role: str
    text: str | None
    bbox: BoundingBox
    center: tuple[int, int]
    confidence: float | None = None


@dataclass(frozen=True)
class VisualObservation:
    """Structured visual observation mapped to original screenshot coordinates."""

    description: str
    screen_size: tuple[int, int]
    elements: tuple[UIElement, ...]


def _map_normalized_bbox(
    raw_bbox: Any,
    original_size: tuple[int, int],
) -> BoundingBox:
    """Validate normalized ``[x1, y1, x2, y2]`` in ``[0, 1]`` and map to pixels."""
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        raise ProviderInvalidResponseError("Element 'bbox' must be a 4-element list.")

    coords: list[float] = []
    for val in raw_bbox:
        if not isinstance(val, (int, float)) or isinstance(val, bool):
            raise ProviderInvalidResponseError("Element 'bbox' coordinates must be numbers.")
        fval = float(val)
        if not (0.0 <= fval <= 1.0):
            raise ProviderInvalidResponseError(
                f"Normalized bbox coordinate {fval} out of [0, 1] range."
            )
        coords.append(fval)

    nx1, ny1, nx2, ny2 = coords
    if nx1 > nx2 or ny1 > ny2:
        raise ProviderInvalidResponseError(
            f"Invalid normalized bbox ordering: {coords}."
        )

    orig_w, orig_h = original_size
    x1 = min(orig_w - 1, max(0, round(nx1 * orig_w)))
    y1 = min(orig_h - 1, max(0, round(ny1 * orig_h)))
    x2 = min(orig_w - 1, max(0, round(nx2 * orig_w)))
    y2 = min(orig_h - 1, max(0, round(ny2 * orig_h)))
    return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2)


def _parse_element(raw: Any, original_size: tuple[int, int]) -> UIElement:
    if not isinstance(raw, dict):
        raise ProviderInvalidResponseError("Each element must be a JSON object.")

    label = raw.get("label")
    role = raw.get("role")
    if not isinstance(label, str) or not label.strip():
        raise ProviderInvalidResponseError("Element 'label' must be a non-empty string.")
    if not isinstance(role, str) or not role.strip():
        raise ProviderInvalidResponseError("Element 'role' must be a non-empty string.")

    text = raw.get("text")
    if text is not None and not isinstance(text, str):
        raise ProviderInvalidResponseError("Element 'text' must be a string or null.")

    confidence_raw = raw.get("confidence")
    confidence: float | None = None
    if confidence_raw is not None:
        if not isinstance(confidence_raw, (int, float)) or isinstance(confidence_raw, bool):
            raise ProviderInvalidResponseError("Element 'confidence' must be a number or null.")
        confidence = float(confidence_raw)
        if not (0.0 <= confidence <= 1.0):
            raise ProviderInvalidResponseError("Element 'confidence' must be in [0, 1].")

    bbox = _map_normalized_bbox(raw.get("bbox"), original_size)
    return UIElement(
        label=label,
        role=role,
        text=text,
        bbox=bbox,
        center=bbox.center,
        confidence=confidence,
    )


class VLMObserver:
    """Observes screenshots using a ``VLMProvider`` and ``ImageProcessor``."""

    def __init__(
        self,
        provider: VLMProvider,
        image_processor: ImageProcessor | None = None,
        prompt: str = _DEFAULT_OBSERVER_PROMPT,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self._provider = provider
        self._image_processor = image_processor or ImageProcessor()
        self._prompt = prompt
        self._temperature = temperature
        self._max_tokens = max_tokens

    def observe(self, screenshot: Image.Image) -> VisualObservation:
        """Process ``screenshot``, query the VLM, and return a ``VisualObservation``."""
        processed = self._image_processor.process(screenshot)
        request = VLMRequest(
            prompt=self._prompt,
            images=(processed.image_input,),
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        response = self._provider.generate(request)

        try:
            data = json.loads(response.text)
        except ValueError as exc:
            raise ProviderInvalidResponseError(
                f"VLMObserver received invalid JSON: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ProviderInvalidResponseError("VLMObserver response must be a JSON object.")

        description = data.get("description")
        if not isinstance(description, str) or not description.strip():
            raise ProviderInvalidResponseError(
                "VLMObserver response missing non-empty 'description'."
            )

        raw_elements = data.get("elements")
        if not isinstance(raw_elements, list):
            raise ProviderInvalidResponseError("VLMObserver response 'elements' must be a list.")

        elements = tuple(_parse_element(el, processed.original_size) for el in raw_elements)
        return VisualObservation(
            description=description,
            screen_size=processed.original_size,
            elements=elements,
        )
