import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
import structlog
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from resume_classifier.agent.tools import Tool

logger = structlog.get_logger(__name__)

SYSTEM_PROMPT = Path(__file__).with_name("prompt.md").read_text()


class ToolCall(BaseModel):
    name: str
    arguments: str
    result: Any


class AgentAnswer(BaseModel):
    answer: str
    tool_calls: list[ToolCall]


class Assistant:
    def __init__(
        self,
        llm: AsyncOpenAI,
        model: str,
        tools: Sequence[Tool[Any]],
        max_steps: int,
    ) -> None:
        self._llm = llm
        self._model = model
        self._tools = {tool.name: tool for tool in tools}
        self._max_steps = max_steps

    async def ask(self, question: str) -> AgentAnswer:
        messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        calls: list[ToolCall] = []
        for _ in range(self._max_steps):
            message = await self._complete(messages, "auto")
            if not message.tool_calls:
                return AgentAnswer(answer=message.content or "", tool_calls=calls)
            messages.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                result = await self._call(call.function.name, call.function.arguments)
                calls.append(
                    ToolCall(
                        name=call.function.name, arguments=call.function.arguments, result=result
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result, ensure_ascii=False, default=str),
                    }
                )
        message = await self._complete(messages, "none")
        return AgentAnswer(answer=message.content or "", tool_calls=calls)

    async def _complete(
        self, messages: list[ChatCompletionMessageParam], tool_choice: Literal["auto", "none"]
    ) -> ChatCompletionMessage:
        response = await self._llm.chat.completions.create(
            model=self._model,
            messages=messages,
            tools=[tool.schema() for tool in self._tools.values()],
            tool_choice=tool_choice,
        )
        logger.info("agent_llm_called", tool_choice=tool_choice, tokens=response.usage.total_tokens)
        return response.choices[0].message

    async def _call(self, name: str, arguments: str) -> Any:
        logger.info("agent_tool_called", tool=name)
        tool = self._tools.get(name)
        if tool is None:
            return {"error": f"Unknown tool {name}"}
        try:
            return await tool.run(tool.arguments_model.model_validate_json(arguments))
        except ValidationError as error:
            return {"error": f"Invalid arguments: {error}"}
        except httpx.HTTPError as error:
            return {"error": repr(error)}
