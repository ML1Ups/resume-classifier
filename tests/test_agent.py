import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from resume_classifier.agent.actions import PendingActions, RequeueResult
from resume_classifier.agent.app import create_app
from resume_classifier.agent.assistant import Assistant, ToolCall
from resume_classifier.agent.tools import (
    ClassifyResume,
    GetTask,
    GetTrace,
    LogQuery,
    MetricsQuery,
    QueryMetrics,
    RequeueDeadLetters,
    RequeueRequest,
    Resume,
    SearchLogs,
    TaskQuery,
    Tool,
    TraceQuery,
)

TRACE_ID = "0af7651916cd43dd8448eb211c80319c"


def completion(content: str | None = None, *calls: tuple[str, Any]) -> dict[str, Any]:
    tool_calls = [
        {
            "id": f"call-{index}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        for index, (name, arguments) in enumerate(calls)
    ]
    return {
        "id": "completion",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls" if calls else "stop",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls or None,
                },
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class ScriptedLlm:
    def __init__(self, *replies: dict[str, Any]) -> None:
        self.requests: list[dict[str, Any]] = []
        self._replies = iter(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request: Any) -> ChatCompletion:
        self.requests.append(request)
        return ChatCompletion.model_validate(next(self._replies))


class Text(BaseModel):
    text: str


class Echo(Tool[Text]):
    name = "echo"
    description = "Return the text"
    arguments_model = Text

    async def run(self, arguments: Text) -> dict[str, str]:
        return {"echo": arguments.text}


class Unreachable(Tool[Text]):
    name = "unreachable"
    description = "Always fails to connect"
    arguments_model = Text

    async def run(self, arguments: Text) -> None:
        raise httpx.ConnectError("connection refused")


class RecordingDeadLetters:
    def __init__(self) -> None:
        self.limits: list[int] = []

    async def requeue(self, limit: int) -> RequeueResult:
        self.limits.append(limit)
        return RequeueResult(requeued=limit, queue_full=False)


def client_for(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://backend")


def assistant(llm: ScriptedLlm, max_steps: int = 4) -> Assistant:
    return Assistant(llm, "test", [Echo(), Unreachable()], max_steps)


async def test_assistant_runs_requested_tool_and_answers() -> None:
    llm = ScriptedLlm(completion(None, ("echo", {"text": "hi"})), completion("done"))

    answer = await assistant(llm).ask("question")

    assert answer.answer == "done"
    assert answer.tool_calls == [
        ToolCall(name="echo", arguments='{"text": "hi"}', result={"echo": "hi"})
    ]
    tool_message = llm.requests[1]["messages"][-1]
    assert tool_message == {"role": "tool", "tool_call_id": "call-0", "content": '{"echo": "hi"}'}
    assert [tool["function"]["name"] for tool in llm.requests[0]["tools"]] == [
        "echo",
        "unreachable",
    ]


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (("echo", {}), "Invalid arguments"),
        (("missing", {}), "Unknown tool missing"),
        (("unreachable", {"text": "hi"}), "ConnectError"),
    ],
)
async def test_assistant_returns_tool_errors_to_model(call: tuple[str, Any], error: str) -> None:
    llm = ScriptedLlm(completion(None, call), completion("explained"))

    answer = await assistant(llm).ask("question")

    assert error in answer.tool_calls[0].result["error"]
    assert error in llm.requests[1]["messages"][-1]["content"]


async def test_assistant_forces_answer_after_last_step() -> None:
    llm = ScriptedLlm(
        completion(None, ("echo", {"text": "1"})),
        completion(None, ("echo", {"text": "2"})),
        completion("final"),
    )

    answer = await assistant(llm, max_steps=2).ask("question")

    assert answer.answer == "final"
    assert [request["tool_choice"] for request in llm.requests] == ["auto", "auto", "none"]


@pytest.mark.parametrize(
    ("query", "logql"),
    [
        (LogQuery(), '{service=~"app|worker|source"} | json'),
        (
            LogQuery(service="worker", level="error", task_id="t-1", event="task_failed"),
            '{service="worker", level="error"} | json | task_id="t-1" | event="task_failed"',
        ),
    ],
)
def test_log_query_builds_logql(query: LogQuery, logql: str) -> None:
    assert query.logql() == logql


async def test_search_logs_returns_short_records_newest_first() -> None:
    requests: list[httpx.Request] = []
    old = {"event": "task_failed", "logger": "worker"}
    new = {
        "event": "task_dead_lettered",
        "container": "worker-1",
        "exception": "Traceback (most recent call last):\n  ...\nKeyError: 'missing'\n",
    }

    def loki(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        streams = [{"stream": {}, "values": [["9", json.dumps(old)]]}]
        streams.append({"stream": {}, "values": [["10", json.dumps(new)]]})
        return httpx.Response(200, json={"data": {"result": streams}})

    records = await SearchLogs(client_for(loki)).run(LogQuery(service="worker", minutes=5))

    assert records == [
        {"event": "task_dead_lettered", "exception": "KeyError: 'missing'"},
        {"event": "task_failed"},
    ]
    params = requests[0].url.params
    assert params["query"] == '{service="worker"} | json'
    assert int(params["end"]) - int(params["start"]) == 5 * 60 * 10**9


@pytest.mark.parametrize(
    ("body", "result"),
    [
        (
            {
                "status": "success",
                "data": {
                    "resultType": "vector",
                    "result": [{"metric": {"queue": "tasks"}, "value": [1, "42"]}],
                },
            },
            [{"labels": {"queue": "tasks"}, "value": "42"}],
        ),
        (
            {"status": "success", "data": {"resultType": "scalar", "result": [1, "2"]}},
            {"value": "2"},
        ),
        ({"status": "error", "error": "parse error"}, {"error": "parse error"}),
    ],
)
async def test_query_metrics_returns_values_or_error(body: dict[str, Any], result: Any) -> None:
    prometheus = client_for(lambda request: httpx.Response(200, json=body))

    assert await QueryMetrics(prometheus).run(MetricsQuery(promql="up")) == result


def span(name: str, start: int, end: int, **extra: Any) -> dict[str, Any]:
    return {"name": name, "startTimeUnixNano": str(start), "endTimeUnixNano": str(end), **extra}


async def test_get_trace_lists_spans_from_trace_start() -> None:
    def resource(service: str) -> dict[str, Any]:
        return {"attributes": [{"key": "service.name", "value": {"stringValue": service}}]}

    process = span(
        "default.tasks process",
        3_000_000,
        9_000_000,
        status={"code": "STATUS_CODE_ERROR"},
        events=[{"name": "exception"}],
        attributes=[
            {"key": "task.attempt", "value": {"intValue": "2"}},
            {"key": "messaging.system", "value": {"stringValue": "rabbitmq"}},
        ],
    )
    batches = [
        {"resource": resource("worker"), "scopeSpans": [{"spans": [process]}]},
        {
            "resource": resource("app"),
            "scopeSpans": [{"spans": [span("POST", 1_000_000, 2_000_000)]}],
        },
    ]
    tempo = client_for(lambda request: httpx.Response(200, json={"batches": batches}))

    spans = await GetTrace(tempo).run(TraceQuery(trace_id=TRACE_ID))

    assert spans == [
        {
            "service": "app",
            "name": "POST",
            "duration_ms": 1.0,
            "status": "STATUS_CODE_UNSET",
            "events": [],
            "attributes": {},
            "offset_ms": 0.0,
        },
        {
            "service": "worker",
            "name": "default.tasks process",
            "duration_ms": 6.0,
            "status": "STATUS_CODE_ERROR",
            "events": ["exception"],
            "attributes": {"task.attempt": "2"},
            "offset_ms": 2.0,
        },
    ]


async def test_get_trace_reports_missing_trace() -> None:
    tempo = client_for(lambda request: httpx.Response(404))

    assert await GetTrace(tempo).run(TraceQuery(trace_id=TRACE_ID)) == {"error": "Trace not found"}


async def test_classify_resume_waits_for_category() -> None:
    task_id = str(uuid4())
    states = iter(["PENDING", "DONE"])

    def api(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"id": task_id, "status": "PENDING"})
        return httpx.Response(200, json={"id": task_id, "status": next(states), "category": "it"})

    task = await ClassifyResume(client_for(api), timeout_seconds=5).run(Resume(text="Python"))

    assert task == {"id": task_id, "status": "DONE", "category": "it"}


async def test_classify_resume_reports_full_queue() -> None:
    def api(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503, json={"detail": "Task queue is full"}, headers={"Retry-After": "13"}
        )

    result = await ClassifyResume(client_for(api), timeout_seconds=5).run(Resume(text="Python"))

    assert result == {"error": "Task queue is full", "retry_after_seconds": 13}


async def test_requeue_tool_only_proposes_action() -> None:
    actions = PendingActions()

    result = await RequeueDeadLetters(actions).run(RequeueRequest(limit=3))

    action = actions.take(UUID(result["action_id"]))
    assert result["status"] == "waiting_for_confirmation"
    assert action is not None
    assert action.limit == 3


@pytest.fixture
def dead_letters() -> RecordingDeadLetters:
    return RecordingDeadLetters()


@pytest.fixture
def actions() -> PendingActions:
    return PendingActions()


def agent_client(
    llm: ScriptedLlm, actions: PendingActions, dead_letters: RecordingDeadLetters
) -> AsyncClient:
    app = create_app(assistant(llm), actions, dead_letters)
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def test_agent_endpoint_returns_answer_and_tool_calls(
    actions: PendingActions, dead_letters: RecordingDeadLetters
) -> None:
    llm = ScriptedLlm(completion(None, ("echo", {"text": "hi"})), completion("done"))

    async with agent_client(llm, actions, dead_letters) as client:
        response = await client.post("/api/v1/agent", json={"question": "How are workers?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "done",
        "tool_calls": [{"name": "echo", "arguments": '{"text": "hi"}', "result": {"echo": "hi"}}],
    }
    assert llm.requests[0]["messages"][1] == {"role": "user", "content": "How are workers?"}


async def test_confirmed_action_runs_once(
    actions: PendingActions, dead_letters: RecordingDeadLetters
) -> None:
    action = actions.propose(2)

    async with agent_client(ScriptedLlm(), actions, dead_letters) as client:
        first = await client.post(f"/api/v1/agent/actions/{action.id}")
        second = await client.post(f"/api/v1/agent/actions/{action.id}")

    assert first.status_code == 200
    assert first.json() == {"requeued": 2, "queue_full": False}
    assert second.status_code == 404
    assert dead_letters.limits == [2]


async def test_get_task_returns_task_from_api() -> None:
    task_id = uuid4()
    requests: list[httpx.Request] = []

    def api(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"id": str(task_id), "status": "DONE"})

    task = await GetTask(client_for(api)).run(TaskQuery(task_id=task_id))

    assert task == {"id": str(task_id), "status": "DONE"}
    assert requests[0].url.path == f"/api/v1/tasks/{task_id}"
