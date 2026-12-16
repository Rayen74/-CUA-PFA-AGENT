"""Entry point and composition root for the Computer Use Agent."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from cua.orchestrator import Limits, Orchestrator, RunReport
from cua.perception.image_processor import ImageProcessor
from cua.perception.vlm_observer import VLMObserver
from cua.platforms.platform_manager import get_desktop_adapter
from cua.providers.llm_provider import OpenRouterLLMProvider
from cua.providers.openrouter_client import OpenRouterClient
from cua.providers.vlm_provider import OpenRouterVLMProvider
from cua.reasoning.controller import VisualActionController
from cua.reasoning.planner import LLMPlanner
from cua.verification.task_verifier import VisualTaskEvaluator


class ConfigurationError(ValueError):
    """Raised when required application or model configuration is missing/invalid."""


@dataclass(frozen=True)
class AppConfig:
    """Validated runtime configuration loaded from YAML and environment."""

    api_key: str
    base_url: str
    timeout_seconds: float
    llm_model: str
    vlm_model: str
    llm_temperature: float
    llm_max_tokens: int
    vlm_temperature: float
    vlm_max_tokens: int
    limits: Limits
    max_image_width: int
    max_image_height: int
    image_mime_type: str
    provider: str = "openrouter"


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"Configuration file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigurationError(f"Configuration file must be a YAML mapping: {path}")
    return data


def load_config(
    models_path: Path = Path("config/models.yaml"),
    settings_path: Path = Path("config/settings.yaml"),
    *,
    load_dotenv_file: bool = True,
) -> AppConfig:
    """Load and validate configuration from ``.env``, ``models.yaml``, and ``settings.yaml``."""
    if load_dotenv_file:
        load_dotenv()

    models_cfg = _load_yaml(models_path)
    settings_cfg = _load_yaml(settings_path)

    provider = str(models_cfg.get("provider", "")).strip().lower()
    if not provider:
        raise ConfigurationError("Model 'provider' is required in models.yaml.")
    if provider != "openrouter":
        raise ConfigurationError(
            f"Unsupported provider {provider!r}; only 'openrouter' is currently supported."
        )

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ConfigurationError("OPENROUTER_API_KEY environment variable is required.")

    base_url = (
        os.environ.get("OPENROUTER_BASE_URL", "").strip()
        or str(models_cfg.get("base_url", "")).strip()
    )
    if not base_url:
        raise ConfigurationError("OpenRouter base_url is required.")

    llm_cfg = models_cfg.get("llm") or {}
    vlm_cfg = models_cfg.get("vlm") or {}

    llm_model = (
        os.environ.get("OPENROUTER_LLM_MODEL", "").strip()
        or str(llm_cfg.get("model", "")).strip()
    )
    vlm_model = (
        os.environ.get("OPENROUTER_VLM_MODEL", "").strip()
        or str(vlm_cfg.get("model", "")).strip()
    )
    if not llm_model:
        raise ConfigurationError("OPENROUTER_LLM_MODEL (or llm.model) is required.")
    if not vlm_model:
        raise ConfigurationError("OPENROUTER_VLM_MODEL (or vlm.model) is required.")

    orch_cfg = settings_cfg.get("orchestrator") or {}
    perc_cfg = settings_cfg.get("perception") or {}

    limits = Limits(
        max_retries_per_subtask=int(orch_cfg.get("max_retries_per_subtask", 2)),
        max_replans=int(orch_cfg.get("max_replans", 1)),
        max_total_steps=int(orch_cfg.get("max_total_steps", 30)),
        settle_delay=float(orch_cfg.get("settle_delay", 0.5)),
        max_history_entries=int(orch_cfg.get("max_history_entries", 10)),
        replay_on_retry=bool(orch_cfg.get("replay_on_retry", False)),
    )

    return AppConfig(
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=float(models_cfg.get("timeout_seconds", 30.0)),
        llm_model=llm_model,
        vlm_model=vlm_model,
        llm_temperature=float(llm_cfg.get("temperature", 0.0)),
        llm_max_tokens=int(llm_cfg.get("max_tokens", 1024)),
        vlm_temperature=float(vlm_cfg.get("temperature", 0.0)),
        vlm_max_tokens=int(vlm_cfg.get("max_tokens", 1024)),
        limits=limits,
        max_image_width=int(perc_cfg.get("max_width", 1280)),
        max_image_height=int(perc_cfg.get("max_height", 720)),
        image_mime_type=str(perc_cfg.get("mime_type", "image/png")),
        provider=provider,
    )


def run_task(task: str, config: AppConfig | None = None) -> RunReport:
    """Compose all CUA components, run ``task``, and close the HTTP client cleanly."""
    cfg = config if config is not None else load_config()
    if cfg.provider != "openrouter":
        raise ConfigurationError(
            f"Unsupported provider {cfg.provider!r}; only 'openrouter' is currently supported."
        )
    client = OpenRouterClient(
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        timeout=cfg.timeout_seconds,
    )
    try:
        llm_provider = OpenRouterLLMProvider(client=client, model=cfg.llm_model)
        vlm_provider = OpenRouterVLMProvider(client=client, model=cfg.vlm_model)
        image_processor = ImageProcessor(
            max_width=cfg.max_image_width,
            max_height=cfg.max_image_height,
            mime_type=cfg.image_mime_type,
        )
        observer = VLMObserver(
            provider=vlm_provider,
            image_processor=image_processor,
            temperature=cfg.vlm_temperature,
            max_tokens=cfg.vlm_max_tokens,
        )
        planner = LLMPlanner(
            provider=llm_provider,
            temperature=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
        )
        controller = VisualActionController(
            llm_provider=llm_provider,
            observer=observer,
            temperature=cfg.llm_temperature,
            max_tokens=cfg.llm_max_tokens,
        )
        evaluator = VisualTaskEvaluator(
            provider=vlm_provider,
            image_processor=image_processor,
            temperature=cfg.vlm_temperature,
            max_tokens=cfg.vlm_max_tokens,
        )
        adapter = get_desktop_adapter()

        orchestrator = Orchestrator(
            adapter=adapter,
            planner=planner,
            actor=controller,
            evaluator=evaluator,
            limits=cfg.limits,
        )
        return orchestrator.run(task)
    finally:
        client.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running a CUA task."""
    parser = argparse.ArgumentParser(description="Run the Computer Use Agent.")
    parser.add_argument("--task", required=True, help="Natural language task to execute.")
    args = parser.parse_args(argv)

    report = run_task(args.task)
    print(f"State: {report.state.value} | Steps: {report.total_steps}")
    if report.failure_reason:
        print(f"Failure reason: {report.failure_reason}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
