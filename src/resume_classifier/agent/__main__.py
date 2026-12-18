import httpx
import uvicorn
from openai import AsyncOpenAI

from resume_classifier.agent.actions import PendingActions, RabbitDeadLetters
from resume_classifier.agent.app import create_app
from resume_classifier.agent.assistant import Assistant
from resume_classifier.agent.config import AgentSettings
from resume_classifier.agent.tools import (
    ClassifyResume,
    GetTask,
    GetTrace,
    QueryMetrics,
    RequeueDeadLetters,
    SearchLogs,
)
from resume_classifier.logs import configure_logging
from resume_classifier.queues import DEAD_LETTER_QUEUE


def main() -> None:
    settings = AgentSettings()
    configure_logging(settings.log_level, settings.log_json)
    actions = PendingActions()
    api = httpx.AsyncClient(base_url=settings.api_url)
    assistant = Assistant(
        AsyncOpenAI(
            base_url=settings.llm_base_url, api_key=settings.llm_api_key.get_secret_value()
        ),
        settings.llm_model,
        [
            SearchLogs(httpx.AsyncClient(base_url=settings.loki_url)),
            QueryMetrics(httpx.AsyncClient(base_url=settings.prometheus_url)),
            GetTrace(httpx.AsyncClient(base_url=settings.tempo_url)),
            GetTask(api),
            ClassifyResume(api, settings.classify_timeout_seconds),
            RequeueDeadLetters(actions),
        ],
        settings.llm_max_steps,
    )
    dead_letters = RabbitDeadLetters(
        settings.rabbitmq_url.get_secret_value(), DEAD_LETTER_QUEUE.name, settings.tasks_queue
    )
    uvicorn.run(
        create_app(assistant, actions, dead_letters),
        host=settings.app_host,
        port=settings.app_port,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
