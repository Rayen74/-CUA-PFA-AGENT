"""Unit tests for cua.main configuration loading and composition."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from cua.main import AppConfig, ConfigurationError, load_config, run_task
from cua.orchestrator import Limits, LoopState, RunReport


def test_load_config_from_yaml_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        "provider: openrouter\n"
        "base_url: https://yaml.example\ntimeout_seconds: 15.0\n"
        "llm:\n  model: yaml-llm\n  temperature: 0.2\n  max_tokens: 500\n"
        "vlm:\n  model: yaml-vlm\n  temperature: 0.1\n  max_tokens: 600\n",
        encoding="utf-8",
    )
    settings_yaml = tmp_path / "settings.yaml"
    settings_yaml.write_text(
        "orchestrator:\n  max_retries_per_subtask: 3\n  max_total_steps: 12\n"
        "perception:\n  max_width: 800\n  max_height: 600\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-secret")
    monkeypatch.setenv("OPENROUTER_LLM_MODEL", "env-llm")
    monkeypatch.delenv("OPENROUTER_VLM_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)

    cfg = load_config(models_yaml, settings_yaml, load_dotenv_file=False)
    assert cfg.provider == "openrouter"
    assert cfg.api_key == "test-secret"
    assert cfg.base_url == "https://yaml.example"
    assert cfg.llm_model == "env-llm"
    assert cfg.vlm_model == "yaml-vlm"
    assert cfg.limits.max_retries_per_subtask == 3
    assert cfg.limits.max_total_steps == 12
    assert cfg.max_image_width == 800
    assert cfg.max_image_height == 600


def test_load_config_missing_api_key_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        "provider: openrouter\nbase_url: https://openrouter.ai\n", encoding="utf-8"
    )
    settings_yaml = tmp_path / "settings.yaml"
    settings_yaml.write_text("orchestrator: {}\n", encoding="utf-8")

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
        load_config(models_yaml, settings_yaml, load_dotenv_file=False)


@pytest.mark.parametrize(
    ("provider_line", "expected_msg"),
    [
        ("", "provider"),
        ("provider: local_ollama\n", "Unsupported provider"),
    ],
)
def test_load_config_missing_or_unsupported_provider_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_line: str,
    expected_msg: str,
) -> None:
    models_yaml = tmp_path / "models.yaml"
    models_yaml.write_text(
        f"{provider_line}base_url: https://openrouter.ai\n"
        "llm:\n  model: m-llm\nvlm:\n  model: m-vlm\n",
        encoding="utf-8",
    )
    settings_yaml = tmp_path / "settings.yaml"
    settings_yaml.write_text("orchestrator: {}\n", encoding="utf-8")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")

    with pytest.raises(ConfigurationError, match=expected_msg):
        load_config(models_yaml, settings_yaml, load_dotenv_file=False)


def test_run_task_closes_client_even_when_orchestrator_fails() -> None:
    cfg = AppConfig(
        api_key="k",
        base_url="https://openrouter.ai",
        timeout_seconds=10.0,
        llm_model="m-llm",
        vlm_model="m-vlm",
        llm_temperature=0.0,
        llm_max_tokens=256,
        vlm_temperature=0.0,
        vlm_max_tokens=256,
        limits=Limits(settle_delay=0.0),
        max_image_width=640,
        max_image_height=480,
        image_mime_type="image/png",
    )
    fake_client = MagicMock()
    fake_orch = MagicMock()
    fake_orch.run.side_effect = RuntimeError("boom")

    with (
        patch("cua.main.OpenRouterClient", return_value=fake_client),
        patch("cua.main.get_desktop_adapter", return_value=MagicMock()),
        patch("cua.main.Orchestrator", return_value=fake_orch),
        pytest.raises(RuntimeError, match="boom"),
    ):
        run_task("open invoice", config=cfg)

    fake_client.close.assert_called_once()


def test_run_task_returns_run_report_and_closes_client() -> None:
    cfg = AppConfig(
        api_key="k",
        base_url="https://openrouter.ai",
        timeout_seconds=10.0,
        llm_model="m-llm",
        vlm_model="m-vlm",
        llm_temperature=0.0,
        llm_max_tokens=256,
        vlm_temperature=0.0,
        vlm_max_tokens=256,
        limits=Limits(settle_delay=0.0),
        max_image_width=640,
        max_image_height=480,
        image_mime_type="image/png",
    )
    fake_client = MagicMock()
    expected = RunReport(state=LoopState.FINISHED, failure_reason=None, total_steps=1, steps=[])
    fake_orch = MagicMock()
    fake_orch.run.return_value = expected

    with (
        patch("cua.main.OpenRouterClient", return_value=fake_client),
        patch("cua.main.get_desktop_adapter", return_value=MagicMock()),
        patch("cua.main.Orchestrator", return_value=fake_orch),
    ):
        report = run_task("open invoice", config=cfg)

    assert report == expected
    fake_client.close.assert_called_once()
