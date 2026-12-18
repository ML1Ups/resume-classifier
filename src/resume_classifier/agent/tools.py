import asyncio
import json
import time
from abc import ABC, abstractmethod
from operator import itemgetter
from typing import Any, ClassVar, Literal, get_args
from uuid import UUID

import httpx
from pydantic import BaseModel, Field

from resume_classifier.agent.actions import PendingActions

MAX_RECORDS = 20
MAX_SPANS = 40
POLL_SECONDS = 0.5
NANOSECONDS_IN_MINUTE = 60 * 10**9
NANOSECONDS_IN_MILLISECOND = 10**6
DROPPED_LOG_FIELDS = frozenset({"logger", "container", "env", "span_id"})
TRACE_ATTRIBUTE_PREFIXES = ("task.", "model.", "http.")


class Tool[Arguments: BaseModel](ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    arguments_model: type[Arguments]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.arguments_model.model_json_schema(),
            },
        }

    @abstractmethod
    async def run(self, arguments: Arguments) -> Any: ...


PipelineService = Literal["app", "worker", "source"]
PIPELINE_SERVICES = f'service=~"{"|".join(get_args(PipelineService))}"'


class LogQuery(BaseModel):
    service: PipelineService | None = None
    level: Literal["debug", "info", "warning", "error"] | None = None
    task_id: str | None = None
    event: str | None = Field(default=None, description="Event name, for example task_failed")
    minutes: int = Field(default=15, ge=1, le=1440)

    def logql(self) -> str:
        labels = {"service": self.service, "level": self.level}
        selector = ", ".join(f"{key}={json.dumps(value)}" for key, value in labels.items() if value)
        fields = {"task_id": self.task_id, "event": self.event}
        filters = "".join(f" | {key}={json.dumps(value)}" for key, value in fields.items() if value)
        return f"{{{selector or PIPELINE_SERVICES}}} | json{filters}"


def summarize_record(line: str) -> dict[str, Any]:
    record = {
        key: value for key, value in json.loads(line).items() if key not in DROPPED_LOG_FIELDS
    }
    if "exception" in record:
        record["exception"] = record["exception"].strip().splitlines()[-1]
    return record


class SearchLogs(Tool[LogQuery]):
    name = "search_logs"
    description = "Search pipeline log records in Loki for the last minutes, newest first"
    arguments_model = LogQuery

    def __init__(self, loki: httpx.AsyncClient) -> None:
        self._loki = loki

    async def run(self, arguments: LogQuery) -> list[dict[str, Any]]:
        end = time.time_ns()
        response = await self._loki.get(
            "/loki/api/v1/query_range",
            params={
                "query": arguments.logql(),
                "start": end - arguments.minutes * NANOSECONDS_IN_MINUTE,
                "end": end,
                "limit": MAX_RECORDS,
                "direction": "backward",
            },
        )
        response.raise_for_status()
        entries = [
            (int(moment), line)
            for stream in response.json()["data"]["result"]
            for moment, line in stream["values"]
        ]
        return [summarize_record(line) for _, line in sorted(entries, reverse=True)[:MAX_RECORDS]]


class MetricsQuery(BaseModel):
    promql: str = Field(description="PromQL expression")


class QueryMetrics(Tool[MetricsQuery]):
    name = "query_metrics"
    description = "Run an instant PromQL query in Prometheus and return current series values"
    arguments_model = MetricsQuery

    def __init__(self, prometheus: httpx.AsyncClient) -> None:
        self._prometheus = prometheus

    async def run(self, arguments: MetricsQuery) -> Any:
        response = await self._prometheus.get("/api/v1/query", params={"query": arguments.promql})
        body = response.json()
        if body["status"] == "error":
            return {"error": body["error"]}
        if body["data"]["resultType"] == "scalar":
            return {"value": body["data"]["result"][1]}
        return [
            {"labels": series["metric"], "value": series["value"][1]}
            for series in body["data"]["result"][:MAX_RECORDS]
        ]


class TraceQuery(BaseModel):
    trace_id: str = Field(pattern="^[0-9a-f]{32}$")


def attribute_values(attributes: list[dict[str, Any]]) -> dict[str, Any]:
    return {item["key"]: next(iter(item["value"].values())) for item in attributes}


def summarize_spans(batches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    spans = [
        {
            "service": attribute_values(batch["resource"]["attributes"])["service.name"],
            "name": span["name"],
            "start": int(span["startTimeUnixNano"]),
            "duration_ms": (int(span["endTimeUnixNano"]) - int(span["startTimeUnixNano"]))
            / NANOSECONDS_IN_MILLISECOND,
            "status": span.get("status", {}).get("code", "STATUS_CODE_UNSET"),
            "events": [event["name"] for event in span.get("events", [])],
            "attributes": {
                key: value
                for key, value in attribute_values(span.get("attributes", [])).items()
                if key.startswith(TRACE_ATTRIBUTE_PREFIXES)
            },
        }
        for batch in batches
        for scope in batch["scopeSpans"]
        for span in scope["spans"]
    ]
    trace_start = min(span["start"] for span in spans)
    for span in spans:
        span["offset_ms"] = (span.pop("start") - trace_start) / NANOSECONDS_IN_MILLISECOND
    return sorted(spans, key=itemgetter("offset_ms"))[:MAX_SPANS]


class GetTrace(Tool[TraceQuery]):
    name = "get_trace"
    description = (
        "Show trace spans from Tempo: service, operation, offset, duration, status, events"
    )
    arguments_model = TraceQuery

    def __init__(self, tempo: httpx.AsyncClient) -> None:
        self._tempo = tempo

    async def run(self, arguments: TraceQuery) -> Any:
        response = await self._tempo.get(f"/api/traces/{arguments.trace_id}")
        if response.status_code == httpx.codes.NOT_FOUND:
            return {"error": "Trace not found"}
        response.raise_for_status()
        return summarize_spans(response.json()["batches"])


class TaskQuery(BaseModel):
    task_id: UUID


class GetTask(Tool[TaskQuery]):
    name = "get_task"
    description = "Show a classification task by id: status, category, model version, times"
    arguments_model = TaskQuery

    def __init__(self, api: httpx.AsyncClient) -> None:
        self._api = api

    async def run(self, arguments: TaskQuery) -> Any:
        return (await self._api.get(f"/api/v1/tasks/{arguments.task_id}")).json()


class Resume(BaseModel):
    text: str = Field(min_length=1, max_length=20000, description="Resume text")


class ClassifyResume(Tool[Resume]):
    name = "classify_resume"
    description = "Submit a resume for classification through the API and wait for its category"
    arguments_model = Resume

    def __init__(self, api: httpx.AsyncClient, timeout_seconds: float) -> None:
        self._api = api
        self._timeout_seconds = timeout_seconds

    async def run(self, arguments: Resume) -> Any:
        response = await self._api.post("/api/v1/tasks", json={"text": arguments.text})
        if response.status_code == httpx.codes.SERVICE_UNAVAILABLE:
            return {
                "error": response.json()["detail"],
                "retry_after_seconds": int(response.headers["Retry-After"]),
            }
        response.raise_for_status()
        task = response.json()
        deadline = time.monotonic() + self._timeout_seconds
        while task["status"] == "PENDING" and time.monotonic() < deadline:
            await asyncio.sleep(POLL_SECONDS)
            task = (await self._api.get(f"/api/v1/tasks/{task['id']}")).json()
        return task


class RequeueRequest(BaseModel):
    limit: int = Field(ge=1, le=100, description="How many messages to move from tasks.dlq")


class RequeueDeadLetters(Tool[RequeueRequest]):
    name = "requeue_dead_letters"
    description = (
        "Propose moving messages from tasks.dlq back to the tasks queue. "
        "The move runs only after a human confirms it"
    )
    arguments_model = RequeueRequest

    def __init__(self, actions: PendingActions) -> None:
        self._actions = actions

    async def run(self, arguments: RequeueRequest) -> dict[str, Any]:
        action = self._actions.propose(arguments.limit)
        return {
            "action_id": str(action.id),
            "status": "waiting_for_confirmation",
            "confirm_with": f"POST /api/v1/agent/actions/{action.id}",
        }
