import logging
import runpy
import socket
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path

import asyncpg
import pytest
import structlog
from fastapi import FastAPI
from faststream.rabbit import TestRabbitBroker
from httpx import ASGITransport, AsyncClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sklearn.dummy import DummyClassifier

from resume_classifier import main
from resume_classifier.config import Settings
from resume_classifier.db import create_pool, create_schema
from resume_classifier.main import create_app
from resume_classifier.model import LoadedModel
from resume_classifier.schemas import ModelInfo

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data/resumes_demo.csv"


@asynccontextmanager
async def running_client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with (
        TestRabbitBroker(app.state.broker),
        app.router.lifespan_context(app),
        AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        yield client


@pytest.fixture
def settings() -> Settings:
    return Settings()


@pytest.fixture
def model() -> LoadedModel:
    pipeline = DummyClassifier(strategy="constant", constant="backend").fit([[0]], ["backend"])
    info = ModelInfo(
        name="resume-classifier",
        alias="champion",
        version="1",
        run_id="unit-run",
        model_uri="models:/resume-classifier/1",
    )
    return LoadedModel(pipeline=pipeline, info=info)


@pytest.fixture(autouse=True)
def loaded_model(monkeypatch: pytest.MonkeyPatch, model: LoadedModel) -> None:
    monkeypatch.setattr(main, "load_models", lambda settings: {"champion": model})


@pytest.fixture
def missing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main, "load_models", lambda settings: {})


@pytest.fixture
def unreachable_settings(settings: Settings) -> Settings:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        free_port = sock.getsockname()[1]
    return settings.model_copy(update={"postgres_host": "127.0.0.1", "postgres_port": free_port})


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    return create_app(settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with running_client(app) as client:
        yield client


@pytest.fixture
async def unreachable_client(unreachable_settings: Settings) -> AsyncIterator[AsyncClient]:
    async with running_client(create_app(unreachable_settings)) as client:
        yield client


@pytest.fixture
async def pool(settings: Settings) -> AsyncIterator[asyncpg.Pool]:
    pool = await create_pool(settings)
    await create_schema(pool)
    yield pool
    async with pool.acquire() as connection:
        await connection.execute("TRUNCATE tasks")
    await pool.close()


@pytest.fixture
def restore_logging() -> Iterator[None]:
    root = logging.getLogger()
    level = root.level
    yield
    for handler in root.handlers[:]:
        if isinstance(handler.formatter, structlog.stdlib.ProcessorFormatter):
            root.removeHandler(handler)
    root.setLevel(level)
    structlog.reset_defaults()


@pytest.fixture
def demo_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restore_logging: None) -> Path:
    output = tmp_path / "evaluation"
    monkeypatch.setattr("sys.argv", ["build", "--source", str(DEMO), "--output", str(output)])
    runpy.run_path(str(ROOT / "scripts/build_evaluation_datasets.py"), run_name="__main__")
    return output


@pytest.fixture(scope="session")
def span_exporter() -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return exporter


@pytest.fixture
def spans(span_exporter: InMemorySpanExporter) -> InMemorySpanExporter:
    span_exporter.clear()
    return span_exporter


@pytest.fixture
def captured_logs() -> Iterator[list[structlog.typing.EventDict]]:
    capture = structlog.testing.LogCapture()
    structlog.configure(processors=[structlog.contextvars.merge_contextvars, capture])
    yield capture.entries
    structlog.reset_defaults()
