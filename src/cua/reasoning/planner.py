"""Generates and updates high-level multi-step plans using an LLMProvider."""

from __future__ import annotations

import json

from cua.providers.base import LLMProvider, LLMRequest, ProviderInvalidResponseError

_DEFAULT_PLANNER_SYSTEM_PROMPT = (
    "You are a desktop task planner. Break the user's task into an ordered list of "
    "concise, executable subtasks. Return ONLY a JSON object with a 'subtasks' key "
    "containing a non-empty list of strings."
)


class LLMPlanner:
    """Concrete ``Planner`` implementation backed by an ``LLMProvider``."""

    def __init__(
        self,
        provider: LLMProvider,
        system_prompt: str = _DEFAULT_PLANNER_SYSTEM_PROMPT,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self._provider = provider
        self._system_prompt = system_prompt
        self._temperature = temperature
        self._max_tokens = max_tokens

    def plan(self, task: str, advice: str | None) -> list[str]:
        """Decompose ``task`` into ordered subtasks, incorporating ``advice`` if given."""
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string.")

        prompt_parts = [f"Task: {task.strip()}"]
        if advice is not None and advice.strip():
            prompt_parts.append(f"Replanning advice: {advice.strip()}")
        prompt_parts.append('Respond with JSON: {"subtasks": ["..."]}')

        response = self._provider.generate(
            LLMRequest(
                prompt="\n".join(prompt_parts),
                system_prompt=self._system_prompt,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        )

        try:
            data = json.loads(response.text)
        except ValueError as exc:
            raise ProviderInvalidResponseError(
                f"LLMPlanner received invalid JSON: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ProviderInvalidResponseError("LLMPlanner response must be a JSON object.")

        subtasks = data.get("subtasks")
        if not isinstance(subtasks, list) or not subtasks:
            raise ProviderInvalidResponseError(
                "LLMPlanner response must contain a non-empty 'subtasks' list."
            )

        cleaned: list[str] = []
        for item in subtasks:
            if not isinstance(item, str) or not item.strip():
                raise ProviderInvalidResponseError(
                    "Each subtask in 'subtasks' must be a non-empty string."
                )
            cleaned.append(item.strip())
        return cleaned
