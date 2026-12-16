"""Visual task evaluator using a VLMProvider to verify subtask outcomes."""

from __future__ import annotations

import json

from cua.core.loop_types import ActionResult, Evaluation, Observation, Verdict
from cua.perception.image_processor import ImageProcessor
from cua.providers.base import ProviderInvalidResponseError, VLMProvider, VLMRequest

_DEFAULT_VERIFIER_PROMPT = (
    "You are a visual task verifier. Compare the BEFORE and AFTER screenshots "
    "for the given subtask and action execution results. Return ONLY a JSON object "
    'with "verdict" ("success", "retry", or "replan") and "advice" (string or null). '
    "Do not declare success if any action failed or the expected visual outcome is missing."
)


class VisualTaskEvaluator:
    """``Evaluator`` implementation backed by a ``VLMProvider``."""

    def __init__(
        self,
        provider: VLMProvider,
        image_processor: ImageProcessor | None = None,
        system_prompt: str = _DEFAULT_VERIFIER_PROMPT,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self._provider = provider
        self._image_processor = image_processor or ImageProcessor()
        self._system_prompt = system_prompt
        self._temperature = temperature
        self._max_tokens = max_tokens

    def evaluate(
        self,
        subtask: str,
        before: Observation,
        after: Observation,
        results: list[ActionResult],
    ) -> Evaluation:
        """Compare before/after screenshots and action results into an ``Evaluation``."""
        if any(not r.success for r in results):
            errors = [r.error for r in results if not r.success and r.error]
            advice = errors[0] if errors else "An action failed during execution."
            return Evaluation(verdict=Verdict.RETRY, advice=advice)

        before_proc = self._image_processor.process(before.screenshot)
        after_proc = self._image_processor.process(after.screenshot)

        results_summary = [{"success": r.success, "error": r.error} for r in results]
        prompt = json.dumps(
            {
                "subtask": subtask,
                "action_results": results_summary,
                "images_order": ["before", "after"],
            }
        )

        response = self._provider.generate(
            VLMRequest(
                prompt=prompt,
                images=(before_proc.image_input, after_proc.image_input),
                system_prompt=self._system_prompt,
                temperature=self._temperature,
                max_tokens=self._max_tokens,
            )
        )

        try:
            data = json.loads(response.text)
        except ValueError as exc:
            raise ProviderInvalidResponseError(
                f"VisualTaskEvaluator received invalid JSON: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ProviderInvalidResponseError(
                "VisualTaskEvaluator response must be a JSON object."
            )

        raw_verdict = data.get("verdict")
        if not isinstance(raw_verdict, str):
            raise ProviderInvalidResponseError("Evaluation 'verdict' must be a string.")
        try:
            verdict = Verdict(raw_verdict.lower().strip())
        except ValueError as exc:
            raise ProviderInvalidResponseError(
                f"Invalid evaluation verdict: {raw_verdict!r}."
            ) from exc

        advice = data.get("advice")
        if advice is not None and not isinstance(advice, str):
            raise ProviderInvalidResponseError("Evaluation 'advice' must be a string or null.")

        if verdict != Verdict.SUCCESS and (advice is None or not advice.strip()):
            advice = "Expected visual outcome was not achieved."

        return Evaluation(verdict=verdict, advice=advice)
