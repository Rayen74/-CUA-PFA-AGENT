"""Mocked end-to-end integration test for the complete CUA agent pipeline."""

from __future__ import annotations

import json

from PIL import Image

from cua.orchestrator import Limits, LoopState, Orchestrator
from cua.perception.image_processor import ImageProcessor
from cua.perception.vlm_observer import VLMObserver
from cua.platforms.base import DesktopAdapter, ScreenSize, ScrollDirection
from cua.providers.base import LLMRequest, LLMResponse, VLMRequest, VLMResponse
from cua.reasoning.controller import VisualActionController
from cua.reasoning.planner import LLMPlanner
from cua.verification.task_verifier import VisualTaskEvaluator


class FakeDesktopAdapter(DesktopAdapter):
    """In-memory DesktopAdapter recording calls and returning synthetic screenshots."""

    def __init__(self, screenshots: list[Image.Image]) -> None:
        self._screenshots = list(screenshots)
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def capture_screen(self) -> Image.Image:
        if len(self._screenshots) > 1:
            return self._screenshots.pop(0)
        return self._screenshots[0]

    def get_screen_size(self) -> ScreenSize:
        return (1920, 1080)

    def click(self, x: int, y: int) -> None:
        self.calls.append(("click", (x, y)))

    def double_click(self, x: int, y: int) -> None:
        self.calls.append(("double_click", (x, y)))

    def right_click(self, x: int, y: int) -> None:
        self.calls.append(("right_click", (x, y)))

    def drag_and_drop(self, x1: int, y1: int, x2: int, y2: int) -> None:
        self.calls.append(("drag_and_drop", (x1, y1, x2, y2)))

    def move_mouse(self, x: int, y: int) -> None:
        self.calls.append(("move_mouse", (x, y)))

    def type_text(self, text: str) -> None:
        self.calls.append(("type_text", (text,)))

    def press_key(self, key: str) -> None:
        self.calls.append(("press_key", (key,)))

    def hotkey(self, *keys: str) -> None:
        self.calls.append(("hotkey", keys))

    def scroll(self, x: int, y: int, direction: ScrollDirection, amount: int) -> None:
        self.calls.append(("scroll", (x, y, direction, amount)))


class ScriptedLLMProvider:
    """Fake LLMProvider returning queued responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(text=self._responses.pop(0))


class ScriptedVLMProvider:
    """Fake VLMProvider returning queued responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def generate(self, request: VLMRequest) -> VLMResponse:
        return VLMResponse(text=self._responses.pop(0))


def test_end_to_end_mocked_invoice_scenario() -> None:
    llm = ScriptedLLMProvider(
        [
            json.dumps({"subtasks": ["Open Invoices folder", "Open November 2026 invoice"]}),
            json.dumps({"actions": [{"type": "double_click", "x": 480, "y": 270}]}),
            json.dumps({"actions": [{"type": "double_click", "x": 960, "y": 540}]}),
        ]
    )
    vlm = ScriptedVLMProvider(
        [
            # Observer step 1
            json.dumps(
                {
                    "description": "Desktop with Invoices_Test folder",
                    "elements": [
                        {
                            "label": "Invoices_Test",
                            "role": "folder",
                            "text": "Invoices_Test",
                            "bbox": [0.2, 0.2, 0.3, 0.3],
                            "confidence": 0.98,
                        }
                    ],
                }
            ),
            # Evaluator step 1
            json.dumps({"verdict": "success", "advice": None}),
            # Observer step 2
            json.dumps(
                {
                    "description": "Invoices_Test folder showing mechanical_invoice_nov_2026.pdf",
                    "elements": [
                        {
                            "label": "mechanical_invoice_nov_2026.pdf",
                            "role": "file",
                            "text": "mechanical_invoice_nov_2026.pdf",
                            "bbox": [0.45, 0.45, 0.55, 0.55],
                            "confidence": 0.99,
                        }
                    ],
                }
            ),
            # Evaluator step 2
            json.dumps({"verdict": "success", "advice": None}),
        ]
    )

    adapter = FakeDesktopAdapter(
        [
            Image.new("RGB", (1920, 1080), color=(0, 0, 0)),
            Image.new("RGB", (1920, 1080), color=(10, 10, 10)),
            Image.new("RGB", (1920, 1080), color=(10, 10, 10)),
            Image.new("RGB", (1920, 1080), color=(20, 20, 20)),
        ]
    )
    processor = ImageProcessor(max_width=1280, max_height=720)
    orch = Orchestrator(
        adapter=adapter,
        planner=LLMPlanner(llm),
        actor=VisualActionController(llm, VLMObserver(vlm, processor)),
        evaluator=VisualTaskEvaluator(vlm, processor),
        limits=Limits(settle_delay=0.0),
        sleep=lambda _s: None,
    )

    report = orch.run("Find the mechanical invoice from November 2026 and open it")
    assert report.state == LoopState.FINISHED
    assert report.total_steps == 2
    assert adapter.calls == [
        ("double_click", (480, 270)),
        ("double_click", (960, 540)),
    ]
