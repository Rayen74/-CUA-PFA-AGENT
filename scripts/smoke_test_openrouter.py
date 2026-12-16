"""Opt-in manual smoke test for real OpenRouter LLM and VLM inference.

Requires valid ``OPENROUTER_API_KEY``, ``OPENROUTER_LLM_MODEL``, and
``OPENROUTER_VLM_MODEL`` in ``.env`` or environment variables. Never run in CI.
"""

from __future__ import annotations

from PIL import Image, ImageDraw

from cua.main import load_config
from cua.providers.base import ImageInput, LLMRequest, VLMRequest
from cua.providers.llm_provider import OpenRouterLLMProvider
from cua.providers.openrouter_client import OpenRouterClient
from cua.providers.vlm_provider import OpenRouterVLMProvider


def _make_synthetic_image() -> Image.Image:
    """Create a small in-memory image with distinct colored shapes and text."""
    img = Image.new("RGB", (320, 180), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 140, 100], fill=(220, 40, 40))
    draw.ellipse([180, 30, 290, 140], fill=(30, 90, 220))
    draw.text((25, 130), "CUA SMOKE TEST", fill=(10, 10, 10))
    return img


def main() -> int:
    """Run real LLM and VLM smoke tests against OpenRouter."""
    cfg = load_config()
    client = OpenRouterClient(
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        timeout=cfg.timeout_seconds,
    )
    try:
        llm = OpenRouterLLMProvider(client=client, model=cfg.llm_model)
        llm_resp = llm.generate(
            LLMRequest(
                prompt="Reply with one short sentence confirming you are online.",
                temperature=cfg.llm_temperature,
                max_tokens=min(cfg.llm_max_tokens, 128),
            )
        )
        if not llm_resp.text.strip():
            print("[FAIL] LLM returned an empty response.")
            return 1
        print(
            f"[PASS] LLM model={cfg.llm_model} | usage_returned={llm_resp.usage is not None}"
        )

        vlm = OpenRouterVLMProvider(client=client, model=cfg.vlm_model)
        vlm_resp = vlm.generate(
            VLMRequest(
                prompt="Describe the visible shapes, colors, and text in this image.",
                images=(ImageInput(image=_make_synthetic_image(), mime_type="image/png"),),
                temperature=cfg.vlm_temperature,
                max_tokens=min(cfg.vlm_max_tokens, 128),
            )
        )
        if not vlm_resp.text.strip():
            print("[FAIL] VLM returned an empty response.")
            return 1
        print(
            f"[PASS] VLM model={cfg.vlm_model} | usage_returned={vlm_resp.usage is not None}"
        )
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
