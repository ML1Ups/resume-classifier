import asyncio
import contextvars
import logging
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Annotated, Any

import asyncpg
import structlog
import uvicorn
from faststream import AckPolicy, BaseMiddleware, Context, ContextRepo
from faststream.asgi import AsgiFastStream, make_ping_asgi
from faststream.exceptions import RejectMessage
from faststream.rabbit import Channel, RabbitBroker, RabbitMessage
from faststream.rabbit.opentelemetry import RabbitTelemetryMiddleware
from opentelemetry import metrics, trace
from opentelemetry.metrics import CallbackOptions, Observation
from opentelemetry.trace import Status, StatusCode
from pydantic import ValidationError

from resume_classifier.config import get_settings
from resume_classifier.db import create_pool, create_schema, save_result
from resume_classifier.logs import configure_logging
from resume_classifier.model import LoadedModel, load_models, predict_labels
from resume_classifier.queues import declare_queues, tasks_queue
from resume_classifier.schemas import TaskMessage
from resume_classifier.telemetry import configure_telemetry

logger = structlog.get_logger(__name__)
tracer = trace.get_tracer(__name__)
meter = metrics.get_meter(__name__)
processed_tasks = meter.create_counter("worker.tasks.processed", unit="{task}")
redeliveries = meter.create_counter("worker.redeliveries", unit="{delivery}")
tasks_in_progress = meter.create_up_down_counter("worker.tasks.in_progress", unit="{task}")
inference_duration = meter.create_histogram("worker.inference.duration", unit="s")

settings = get_settings()
executor = ThreadPoolExecutor(max_workers=settings.worker_threads)


def observe_queue_limit(_: CallbackOptions) -> Iterable[Observation]:
    return [Observation(settings.queue_max_length)]


meter.create_observable_gauge("tasks.queue.limit", [observe_queue_limit], unit="{message}")


def attempt_number(message: Any) -> int:
    return message.headers.get("x-delivery-count", 0) + 1


class TaskContextMiddleware(BaseMiddleware):
    async def on_receive(self) -> None:
        attempt = attempt_number(self.msg)
        structlog.contextvars.bind_contextvars(task_id=self.msg.correlation_id, attempt=attempt)
        if attempt > 1:
            redeliveries.add(1)

    async def consume_scope(self, call_next: Any, msg: RabbitMessage) -> Any:
        try:
            return await call_next(msg)
        except ValidationError:
            logger.exception("task_dead_lettered", reason="invalid_message")
            processed_tasks.add(1, {"result": "dlq"})
            raise


broker = RabbitBroker(
    settings.rabbitmq_url.get_secret_value(),
    default_channel=Channel(prefetch_count=settings.worker_prefetch),
    middlewares=[RabbitTelemetryMiddleware(), TaskContextMiddleware],
    logger=logging.getLogger(__name__),
)


def infer(model: LoadedModel, text: str) -> str:
    with tracer.start_as_current_span(
        "inference",
        attributes={"model.alias": model.info.alias, "model.version": model.info.version},
    ):
        started = time.perf_counter()
        time.sleep(settings.inference_seconds)
        category = str(predict_labels(model, [text])[0])
        inference_duration.record(time.perf_counter() - started)
        return category


async def store_result(pool: asyncpg.Pool, task: TaskMessage, category: str, version: str) -> None:
    with tracer.start_as_current_span("save_result", attributes={"task.category": category}):
        await save_result(pool, task, category, version)


def report_failure(error: Exception, attempt: int) -> None:
    span = trace.get_current_span()
    span.record_exception(error)
    span.set_status(Status(StatusCode.ERROR, repr(error)))
    if attempt > settings.delivery_limit:
        span.add_event("dead_lettered", {"task.attempt": attempt})
        logger.error("task_dead_lettered", reason="delivery_limit", exc_info=error)
        processed_tasks.add(1, {"result": "dlq"})
    else:
        logger.error("task_failed", exc_info=error)
        processed_tasks.add(1, {"result": "error"})


@broker.subscriber(tasks_queue(settings), ack_policy=AckPolicy.REJECT_ON_ERROR)
async def handle(
    task: TaskMessage,
    message: RabbitMessage,
    models: Annotated[dict[str, LoadedModel], Context()],
    pool: Annotated[asyncpg.Pool, Context()],
) -> None:
    attempt = attempt_number(message.raw_message)
    span = trace.get_current_span()
    span.set_attribute("task.attempt", attempt)
    span.set_attribute("task.queue_seconds", (datetime.now(UTC) - task.created_at).total_seconds())
    tasks_in_progress.add(1)
    try:
        model = models[task.model]
        category = await asyncio.get_running_loop().run_in_executor(
            executor, contextvars.copy_context().run, infer, model, task.text
        )
        await store_result(pool, task, category, model.info.version)
    except Exception as error:
        report_failure(error, attempt)
        raise RejectMessage(requeue=True) from error
    else:
        processed_tasks.add(1, {"result": "ok"})
        logger.info("task_processed", category=category, model_version=model.info.version)
    finally:
        tasks_in_progress.add(-1)


async def startup(context: ContextRepo) -> None:
    models = await asyncio.to_thread(load_models, settings)
    if not models:
        raise RuntimeError("No models are loaded from MLflow")
    pool = await create_pool(settings)
    await create_schema(pool)
    context.set_global("models", models)
    context.set_global("pool", pool)
    await broker.connect()
    await declare_queues(broker, settings)
    logger.info(
        "worker_started",
        threads=settings.worker_threads,
        prefetch=settings.worker_prefetch,
        inference_seconds=settings.inference_seconds,
        model_aliases=sorted(models),
    )


async def stopping() -> None:
    logger.info("worker_stopping", graceful_timeout_seconds=broker.config.graceful_timeout)


async def shutdown(pool: Annotated[asyncpg.Pool, Context()]) -> None:
    executor.shutdown()
    await pool.close()
    logger.info("worker_stopped")


app = AsgiFastStream(
    broker,
    logger=logging.getLogger(__name__),
    asgi_routes=[("/health", make_ping_asgi(broker, timeout=5.0))],
    on_startup=[startup],
    on_shutdown=[stopping],
    after_shutdown=[shutdown],
)


def main() -> None:
    configure_logging(settings.log_level, settings.log_json)
    configure_telemetry(settings)
    uvicorn.run(
        app,
        host=settings.app_host,
        port=settings.app_port,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
