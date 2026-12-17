import json
import logging

import pytest
import structlog
from httpx import AsyncClient
from opentelemetry import trace
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from structlog.testing import capture_logs

from resume_classifier.logs import configure_logging

tracer = trace.get_tracer(__name__)


async def test_response_has_generated_request_id(client: AsyncClient) -> None:
    response = await client.get("/healthz")

    assert len(response.headers["X-Request-ID"]) == 32


async def test_request_id_is_taken_from_request(client: AsyncClient) -> None:
    response = await client.get("/healthz", headers={"X-Request-ID": "test-request"})

    assert response.headers["X-Request-ID"] == "test-request"


async def test_request_is_logged(client: AsyncClient) -> None:
    with capture_logs() as logs:
        await client.get("/healthz")

    [entry] = [log for log in logs if log["event"] == "request_finished"]
    assert entry["log_level"] == "debug"
    assert entry["method"] == "GET"
    assert entry["path"] == "/healthz"
    assert entry["status_code"] == 200
    assert entry["duration_ms"] >= 0


@pytest.mark.usefixtures("restore_logging")
def test_json_logs_include_structlog_and_stdlib_records(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO", json_logs=True)

    structlog.get_logger("test").info("structlog_event", key="value")
    logging.getLogger("uvicorn.error").warning("stdlib event")

    first, second = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert first["event"] == "structlog_event"
    assert first["key"] == "value"
    assert first["level"] == "info"
    assert first["logger"] == "test"
    assert "timestamp" in first
    assert second["event"] == "stdlib event"
    assert second["level"] == "warning"
    assert second["logger"] == "uvicorn.error"


@pytest.mark.usefixtures("restore_logging")
def test_logs_below_level_are_dropped(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("WARNING", json_logs=True)

    structlog.get_logger("test").info("hidden_event")

    assert capsys.readouterr().out == ""


@pytest.mark.usefixtures("restore_logging")
def test_console_logs_are_human_readable(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json_logs=False)

    structlog.get_logger("test").info("console_event")

    assert "console_event" in capsys.readouterr().out


async def test_regular_request_is_logged_at_info(client: AsyncClient) -> None:
    with capture_logs() as logs:
        await client.get("/api/v1/version")

    [entry] = [log for log in logs if log["event"] == "request_finished"]
    assert entry["log_level"] == "info"


@pytest.mark.usefixtures("restore_logging")
def test_records_inside_span_carry_trace_and_span_ids(
    capsys: pytest.CaptureFixture[str],
    spans: InMemorySpanExporter,
) -> None:
    configure_logging("INFO", json_logs=True)

    with tracer.start_as_current_span("work") as span:
        structlog.get_logger("test").info("inside")
        logging.getLogger("aio_pika").warning("library")
    structlog.get_logger("test").info("outside")

    inside, library, outside = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    context = span.get_span_context()
    assert inside["trace_id"] == trace.format_trace_id(context.trace_id)
    assert inside["span_id"] == trace.format_span_id(context.span_id)
    assert library["trace_id"] == inside["trace_id"]
    assert "trace_id" not in outside
