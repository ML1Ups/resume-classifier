from uuid import UUID

import structlog
from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from resume_classifier import __version__
from resume_classifier.agent.actions import DeadLetters, PendingActions, RequeueResult
from resume_classifier.agent.assistant import AgentAnswer, Assistant
from resume_classifier.api import healthz
from resume_classifier.logs import log_requests

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/api/v1/agent", tags=["agent"])


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)


@router.post("")
async def ask(payload: Question, request: Request) -> AgentAnswer:
    answer = await request.app.state.assistant.ask(payload.question)
    logger.info("agent_answered", tool_calls=[call.name for call in answer.tool_calls])
    return answer


@router.post(
    "/actions/{action_id}",
    responses={status.HTTP_404_NOT_FOUND: {"description": "No pending action"}},
)
async def confirm_action(action_id: UUID, request: Request) -> RequeueResult:
    action = request.app.state.actions.take(action_id)
    if action is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Action not found")
    result = await request.app.state.dead_letters.requeue(action.limit)
    logger.info("dead_letters_requeued", action_id=str(action_id), **result.model_dump())
    return result


def create_app(assistant: Assistant, actions: PendingActions, dead_letters: DeadLetters) -> FastAPI:
    app = FastAPI(title="Resume Classifier Agent", version=__version__)
    app.state.assistant = assistant
    app.state.actions = actions
    app.state.dead_letters = dead_letters
    app.middleware("http")(log_requests)
    app.include_router(healthz.router)
    app.include_router(router)
    return app
