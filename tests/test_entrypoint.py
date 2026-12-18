from typing import Any

import pytest
from fastapi import FastAPI

from resume_classifier import __main__ as entrypoint
from resume_classifier.agent import __main__ as agent_entrypoint
from resume_classifier.config import get_settings


@pytest.mark.usefixtures("restore_logging")
def test_main_runs_uvicorn_with_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(
        entrypoint.uvicorn,
        "run",
        lambda app, **kwargs: calls.append((app, kwargs)),
    )
    monkeypatch.setattr(entrypoint, "configure_telemetry", lambda settings: None)

    entrypoint.main()

    settings = get_settings()
    [(app, kwargs)] = calls
    assert isinstance(app, FastAPI)
    assert kwargs == {
        "host": settings.app_host,
        "port": settings.app_port,
        "log_config": None,
        "access_log": False,
    }


@pytest.mark.usefixtures("restore_logging")
def test_agent_main_runs_uvicorn_with_agent_app(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(
        agent_entrypoint.uvicorn,
        "run",
        lambda app, **kwargs: calls.append((app, kwargs)),
    )
    for name, value in {
        "LLM_BASE_URL": "http://llm/v1",
        "LLM_MODEL": "test",
        "LLM_API_KEY": "test-key",
        "API_URL": "http://app:8000",
        "LOKI_URL": "http://loki:3100",
        "PROMETHEUS_URL": "http://prometheus:9090",
        "TEMPO_URL": "http://tempo:3200",
    }.items():
        monkeypatch.setenv(name, value)

    agent_entrypoint.main()

    [(app, kwargs)] = calls
    assert app.title == "Resume Classifier Agent"
    assert set(app.openapi()["paths"]) >= {
        "/healthz",
        "/api/v1/agent",
        "/api/v1/agent/actions/{action_id}",
    }
    assert kwargs["log_config"] is None
