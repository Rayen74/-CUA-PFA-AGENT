"""Selects the next GUI actions using VLMObserver and LLMProvider."""

from __future__ import annotations

import json
from typing import Any

from cua.core.loop_types import (
    ActorContext,
    HistoryRedactionPolicy,
    RawAction,
    serialize_history_for_model,
)
from cua.perception.vlm_observer import VisualObservation, VLMObserver
from cua.providers.base import LLMProvider, LLMRequest, ProviderInvalidResponseError

_SUPPORTED_ACTION_TYPES = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "move_mouse",
        "drag_and_drop",
        "type_text",
        "press_key",
        "hotkey",
        "scroll",
    }
)

_DEFAULT_CONTROLLER_SYSTEM_PROMPT = (
    "You are a GUI action controller. Given a subtask, the visual observation "
    "(with pixel coordinates in the original screenshot), and execution history, "
    "return ONLY a JSON object with an 'actions' list of GUI actions. "
    "Supported types: click, double_click, right_click, move_mouse, drag_and_drop, "
    "type_text, press_key, hotkey, scroll. Always ground coordinates in the observation."
)


def _format_observation(obs: VisualObservation) -> dict[str, Any]:
    return {
        "description": obs.description,
        "screen_size": list(obs.screen_size),
        "elements": [
            {
                "label": el.label,
                "role": el.role,
                "text": el.text,
                "bbox": [el.bbox.x1, el.bbox.y1, el.bbox.x2, el.bbox.y2],
                "center": list(el.center),
                "confidence": el.confidence,
            }
            for el in obs.elements
        ],
    }


class VisualActionController:
    """Concrete ``Actor`` using ``VLMObserver`` and ``LLMProvider``."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        observer: VLMObserver,
        *,
        history_policy: HistoryRedactionPolicy | None = None,
        system_prompt: str = _DEFAULT_CONTROLLER_SYSTEM_PROMPT,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self._llm = llm_provider
        self._observer = observer
        self._history_policy = history_policy
        self._system_prompt = system_prompt
        self._temperature = temperature
        self._max_tokens = max_tokens

    def act(
        self,
        subtask: str,
        context: ActorContext,
        advice: str | None,
    ) -> list[RawAction]:
        """Observe the screen, reason with the LLM, and return raw action dicts."""
        visual_obs = self._observer.observe(context.observation.screenshot)
        serialized_history = serialize_history_for_model(
            context.history, policy=self._history_policy
        )

        payload = {
            "subtask": subtask,
            "advice": advice,
            "observation": _format_observation(visual_obs),
            "history": serialized_history,
        }
        response = self._llm.generate(
            LLMRequest(
                prompt=json.dumps(payload),
                system_prompt=self._system_prompt,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        )

        try:
            data = json.loads(response.text)
        except ValueError as exc:
            raise ProviderInvalidResponseError(
                f"VisualActionController received invalid JSON: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ProviderInvalidResponseError(
                "VisualActionController response must be a JSON object."
            )

        raw_actions = data.get("actions")
        if not isinstance(raw_actions, list) or not raw_actions:
            raise ProviderInvalidResponseError(
                "VisualActionController response must contain a non-empty 'actions' list."
            )

        validated_dicts: list[RawAction] = []
        for item in raw_actions:
            if not isinstance(item, dict):
                raise ProviderInvalidResponseError("Each action must be a JSON object.")
            action_type = item.get("type")
            if not isinstance(action_type, str) or action_type not in _SUPPORTED_ACTION_TYPES:
                raise ProviderInvalidResponseError(
                    f"Unsupported or missing action type: {action_type!r}."
                )
            validated_dicts.append(item)
        return validated_dicts
